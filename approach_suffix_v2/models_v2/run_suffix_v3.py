"""POPS v3 (spec/SPEC-pops-v3.md): standalone copy of run_suffix_v2.py (no v2 import, so v2 can be
deleted). Changes vs v2: v3 model (GATv2EncoderGRUDecoderNewBlockV3NoTime, readout concat(attention pool, sum pool)),
METHOD_NAME / results dir, CSV `model` value, and the predicted suffixes are saved per sample to
<log>_predictions.pt (<log>_predictions_<tag>.pt for the perturbed evals) as a list of (acts, nb_bits), the pairs
scored by bucket_order_similarity (format of prediction_instability).
The pre-split flip / random evals of the v2 graph script are not copied (v3 uses prefixflip /
prefixrandom only).

Train and evaluate GATv2EncoderGRUDecoderNewBlockV3NoTime for activity
suffix + new-block (partial-order) prediction.  No time outputs.  Same
GATv2 encoder + GRU decoder as suffix_time_v2, but the decoder is fed back
with the previous activity and new-block bit instead of tss/tsp.
Training is teacher-forced; inference is greedy autoregressive.

Usage
-----
    python run_suffix_v3.py <log_name> [results_dir]

Loads pre-built datasets from results_per_log/<log_name>/:
    train_graphdataset.pt, val_graphdataset.pt, test_graphdataset.pt

Run create_general_data.py first to generate these files.
"""
import argparse
import csv
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from model_suffix_v3 import GATv2EncoderGRUDecoderNewBlockV3NoTime
from partial_order_metrics import ges_exact_compute_sample, bucket_order_similarity

# ─── Hyperparameters ──────────────────────────────────────────────────────────
D_MODEL      = 128
DROPOUT      = 0.2
N_GRU_LAYERS = 1
N_GNN_LAYERS = 2
NHEAD        = 8     # GATv2 heads (was the model default; constant since pops-tuning)
LR           = 0.002
MAX_EPOCHS   = 200
PATIENCE     = 24
LR_PATIENCE  = 10
MAX_NORM     = 2.0
BATCH_SIZE   = 128

# ─── New-block loss weight ────────────────────────────────────────────────────
NB_WEIGHT = 1.0   # scalar multiplier on the new-block BCE loss term

METHOD_NAME = 'gatv2_gru_nb_v3_actnb'
GES_WORKERS = 4
COMPUTE_GES = True   # False → skip GES (reported as nan)


# ─── Loss ─────────────────────────────────────────────────────────────────────

def _masked_ce(act_logits, act_targets, num_activities):
    return F.cross_entropy(
        act_logits.view(-1, num_activities),
        act_targets.view(-1),
        ignore_index=0,
    )


def _new_block_bce(nb_logits, act_targets, nb_targets, num_activities, nb_pos_weight):
    """BCE over real (non-padding, non-EOS) positions; target from new_block_label."""
    logits  = nb_logits.view(-1)
    targets = nb_targets.view(-1)
    acts    = act_targets.view(-1)
    is_real    = (acts != 0) & (acts != num_activities - 1)
    pos_weight = torch.tensor([nb_pos_weight], device=logits.device)
    raw = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction='none')
    return raw[is_real].mean()


def _loss(act_logits, nb_logits, data, num_activities, nb_pos_weight):
    ce  = _masked_ce(act_logits, data.act_label_seq, num_activities)
    nb  = _new_block_bce(nb_logits, data.act_label_seq, data.new_block_label,
                         num_activities, nb_pos_weight)
    return ce + NB_WEIGHT * nb


# ─── Metrics ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def _compute_metrics(suffix_acts, suffix_nb, act_labels, nb_labels,
                     num_activities, compute_ges=False, compute_first_step=False, exact_ges=True):
    device  = suffix_acts.device
    N, W    = suffix_acts.shape
    end_tok = num_activities - 1

    actual_length = (act_labels == end_tok).to(torch.int64).argmax(dim=-1)

    has_end     = (suffix_acts == end_tok).any(dim=-1)
    first_end   = (suffix_acts == end_tok).to(torch.int64).argmax(dim=-1)
    pred_length = torch.where(has_end, first_end, torch.full_like(first_end, W - 1))

    counting    = torch.arange(W, device=device).unsqueeze(0)
    batch_range = torch.arange(N, device=device)

    # ── Damerau-Levenshtein similarity ────────────────────────────────────────
    # END token excluded; no END predicted → all W predicted activities kept
    len_pred   = torch.where(has_end, first_end, torch.full_like(first_end, W))
    len_actual = actual_length
    max_len    = torch.maximum(len_pred, len_actual).clamp(min=1).float()

    d  = torch.full((N, W + 1, W + 1), fill_value=0, dtype=torch.int64, device=device)
    ar = torch.arange(W + 1, device=device).unsqueeze(0)
    d[:, 0, :] = ar
    d[:, :, 0] = ar
    for i in range(1, W + 1):
        for j in range(1, W + 1):
            cost         = torch.where(suffix_acts[:, i-1] == act_labels[:, j-1], 0, 1)
            deletion     = d[:, i-1, j]   + 1
            insertion    = d[:, i, j-1]   + 1
            substitution = d[:, i-1, j-1] + cost
            d[:, i, j]  = torch.minimum(torch.minimum(deletion, insertion), substitution)
            if i > 1 and j > 1:
                tpos_true   = (
                    (suffix_acts[:, i-1] == act_labels[:, j-2]) &
                    (suffix_acts[:, i-2] == act_labels[:, j-1])
                )
                min_og_tpos = torch.minimum(d[:, i, j], d[:, i-2, j-2] + cost)
                d[:, i, j]  = torch.where(tpos_true, min_og_tpos, d[:, i, j])
    dl_per_inst = 1.0 - d[batch_range, len_pred, len_actual].float() / max_len
    dl_sim = dl_per_inst.mean().item()

    mean_pred_len   = (pred_length   + 1).float().mean().item()
    mean_actual_len = (actual_length + 1).float().mean().item()

    # ── New-block F1 and accuracy ──────────────────────────────────────────────
    is_real = (act_labels != 0) & (act_labels != end_tok)              # (N, W)

    after_pred_eos = counting > pred_length.unsqueeze(-1)              # (N, W)
    nb_clean       = suffix_nb.clone()
    nb_clean[after_pred_eos] = 0.0

    nb_pred = (nb_clean[is_real] > 0.5).long()
    nb_true = (nb_labels[is_real] > 0.5).long()

    tp = ((nb_pred == 1) & (nb_true == 1)).sum().item()
    fp = ((nb_pred == 1) & (nb_true == 0)).sum().item()
    fn = ((nb_pred == 0) & (nb_true == 1)).sum().item()
    tn = ((nb_pred == 0) & (nb_true == 0)).sum().item()
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    nb_f1     = 2 * precision * recall / max(precision + recall, 1e-8)
    nb_acc    = (nb_pred == nb_true).float().mean().item() if nb_pred.numel() > 0 else 0.0

    # ── First-step accuracy and weighted F1 ──────────────────────────────────
    if compute_first_step:
        fp0   = suffix_acts[:, 0]
        ft0   = act_labels[:, 0]
        mask0 = ft0 != 0
        fp0, ft0  = fp0[mask0], ft0[mask0]
        first_acc = (fp0 == ft0).float().mean().item() if fp0.numel() > 0 else 0.0
        total     = ft0.numel()
        wf1_sum   = 0.0
        for c in ft0.unique():
            support = (ft0 == c).sum().item()
            tp_c    = ((fp0 == c) & (ft0 == c)).sum().item()
            fp_c    = ((fp0 == c) & (ft0 != c)).sum().item()
            fn_c    = ((fp0 != c) & (ft0 == c)).sum().item()
            pr      = tp_c / max(tp_c + fp_c, 1)
            re      = tp_c / max(tp_c + fn_c, 1)
            wf1_sum += (2 * pr * re / max(pr + re, 1e-8)) * support
        first_f1 = wf1_sum / max(total, 1)
    else:
        first_acc = first_f1 = None

    ges = None
    bo  = None
    if compute_ges:
        pred_len_ges = torch.where(has_end, pred_length, torch.full_like(pred_length, W))
        sa_cpu, la_cpu   = suffix_acts.cpu(), act_labels.cpu()
        nbp_cpu, nbl_cpu = suffix_nb.cpu(), nb_labels.cpu()
        pl_cpu, al_cpu   = pred_len_ges.cpu(), actual_length.cpu()
        args_list = [
            (sa_cpu[i, :int(pl_cpu[i])].tolist(),
             (nbp_cpu[i, :int(pl_cpu[i])] > 0.5).tolist(),
             la_cpu[i, :int(al_cpu[i])].tolist(),
             (nbl_cpu[i, :int(al_cpu[i])] > 0.5).tolist())
            for i in range(N)
        ]
        if COMPUTE_GES and exact_ges:
            try:
                with ProcessPoolExecutor(max_workers=GES_WORKERS) as pool:
                    ges_vals = list(pool.map(ges_exact_compute_sample, args_list))
            except Exception:
                ges_vals = [ges_exact_compute_sample(a) for a in args_list]
        else:
            ges_vals = [float('nan')] * len(args_list)
        ges = sum(ges_vals) / len(ges_vals) if ges_vals else 1.0
        bo_vals = [bucket_order_similarity(*a) for a in args_list]
        bo = {}
        for k, name in enumerate(('order', 'content', 'combined')):
            vals = [v[k] for v in bo_vals]
            bo[f'{name}_vals'] = vals
            bo[name] = sum(vals) / len(vals) if vals else 1.0
        bo['preds'] = [(a[0], a[1]) for a in args_list]   # v3: predicted (acts, nb_bits) per sample

    return (dl_sim, mean_pred_len, mean_actual_len, nb_f1, nb_acc, first_acc, first_f1, ges,
            tp, fp, fn, tn,
            actual_length.tolist(), dl_per_inst.tolist(),
            ges_vals if compute_ges else [], bo)


# ─── Evaluation pass ──────────────────────────────────────────────────────────

@torch.no_grad()
def _evaluate(model, loader, device, num_activities, window_size,
              compute_ges=False, compute_first_step=False, do_eval=True, exact_ges=True):
    model.eval()
    all_acts, all_nb = [], []
    all_lbl_acts, all_lbl_nb = [], []

    inference_start = time.time()
    for data in loader:
        data = data.to(device)
        B    = data.num_graphs
        acts, nb = model(data, window_size=window_size)
        all_acts.append(acts.cpu())
        all_nb.append(nb.cpu())
        all_lbl_acts.append(data.act_label_seq.view(B, window_size).cpu())
        all_lbl_nb.append(data.new_block_label.view(B, window_size).cpu())
    inference_time = time.time() - inference_start

    if not do_eval:
        return inference_time

    evaluation_start = time.time()
    sa  = torch.cat(all_acts,     dim=0)
    snb = torch.cat(all_nb,       dim=0)
    la  = torch.cat(all_lbl_acts, dim=0)
    lnb = torch.cat(all_lbl_nb,   dim=0)

    result = _compute_metrics(sa, snb, la, lnb, num_activities,
                              compute_ges=compute_ges,
                              compute_first_step=compute_first_step,
                              exact_ges=exact_ges)
    evaluation_time = time.time() - evaluation_start
    return (*result, inference_time, evaluation_time)


# ─── Main ─────────────────────────────────────────────────────────────────────

def run(log_name: str, results_dir: str = None, run_id: int = 0,
        do_train: bool = True, do_eval: bool = True,
        eval_split: str = 'test', hparams: dict = None):
    """eval_split / hparams are used by tune_pops.py (spec/SPEC-pops-tuning.md).
    hparams overrides the module constants (keys below); None = the normal run.
    eval_split='val': train, then score the best checkpoint on the validation set
    (BOS, DLS) -> val_scores.pkl in results_dir; nothing of the test set is used."""
    hp = dict(hparams or {})
    _unknown = set(hp) - {'d_model', 'n_gnn_layers', 'n_gru_layers', 'nhead', 'dropout', 'lr',
                          'batch_size', 'max_epochs'}
    assert not _unknown, f"unknown hparams: {_unknown}"
    assert eval_split in ('test', 'val'), eval_split
    d_model, dropout = hp.get('d_model', D_MODEL), hp.get('dropout', DROPOUT)
    n_gnn_layers, n_gru_layers = hp.get('n_gnn_layers', N_GNN_LAYERS), hp.get('n_gru_layers', N_GRU_LAYERS)
    nhead, lr, batch_size = hp.get('nhead', NHEAD), hp.get('lr', LR), hp.get('batch_size', BATCH_SIZE)
    max_epochs = hp.get('max_epochs', MAX_EPOCHS)
    torch.manual_seed(run_id)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run_id)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False

    results_dir = results_dir or f'results_time_{METHOD_NAME}'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}\nLog : {log_name}\nDevice : {device}\n{'='*60}")

    # ── Load pre-built datasets ───────────────────────────────────────────────
    data_dir   = os.path.join("approach_suffix_v2", 'results_per_log', log_name)
    train_data = torch.load(os.path.join(data_dir, 'train_graphdataset.pt'), weights_only=False)
    val_data   = torch.load(os.path.join(data_dir, 'val_graphdataset.pt'),   weights_only=False)
    test_data  = torch.load(os.path.join(data_dir, 'test_graphdataset.pt'),  weights_only=False)

    with open(os.path.join(data_dir, f'{log_name}_cardin_list_prefix.pkl'), 'rb') as f:
        pref_cat_cars = pickle.load(f)
    with open(os.path.join(data_dir, 'tss_index.txt')) as f:
        tss_index = int(f.read())   # column of ts_start in data.x
    window_size    = train_data[0].suffix_act.shape[0]
    num_activities = pref_cat_cars[-1] + 2

    # Class weight for new-block BCE: ratio of 0s to 1s among real (non-pad, non-EOS) positions.
    eos_tok     = num_activities - 1
    nb_ones = nb_zeros = 0
    for s in train_data:
        is_real = (s.act_label_seq != 0) & (s.act_label_seq != eos_tok)
        nb_real = s.new_block_label[is_real]
        nb_ones  += (nb_real > 0.5).sum().item()
        nb_zeros += (nb_real < 0.5).sum().item()
    nb_pos_weight = nb_zeros / max(nb_ones, 1)

    print(f"num_activities={num_activities}  window_size={window_size}  "
          f"nb_pos_weight={nb_pos_weight:.2f}")

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,  drop_last=True)
    val_loader   = DataLoader(val_data,   batch_size=BATCH_SIZE, shuffle=False)

    # ── Build model ───────────────────────────────────────────────────────────
    model = GATv2EncoderGRUDecoderNewBlockV3NoTime(
        num_activities=num_activities,
        tss_index=tss_index,
        d_model=d_model,
        dropout=dropout,
        n_gru_layers=n_gru_layers,
        n_gnn_layers=n_gnn_layers,
        nhead=nhead,
    ).to(device)
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {num_trainable_params:,}")

    os.makedirs(results_dir, exist_ok=True)
    best_model_path = os.path.join(results_dir, f'{log_name}_{METHOD_NAME}.pt')

    if do_train:
        optimizer    = torch.optim.NAdam(model.parameters(), lr=lr)
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=LR_PATIENCE, threshold=1e-4, min_lr=0)

        best_bo       = -1.0     # validation BOS: early stopping, checkpoint, LR scheduler
        patience_count = 0
        train_start    = time.time()

        # ── Training loop ─────────────────────────────────────────────────────────
        for epoch in range(max_epochs):
            torch.manual_seed(epoch)
            model.train()
            total_loss, n_batches = 0.0, 0

            for data in train_loader:
                data = data.to(device)
                optimizer.zero_grad()
                act_logits, nb_logits = model(data, window_size=window_size)
                loss = _loss(act_logits, nb_logits, data, num_activities, nb_pos_weight)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM)
                optimizer.step()
                total_loss += loss.item()
                n_batches  += 1

            train_loss = total_loss / max(n_batches, 1)

            (dl_sim, mean_pred_len, mean_actual_len, nb_f1, nb_acc,
             _, _, _, _, _, _, _, _, _, _, bo, _, _) = _evaluate(
                model, val_loader, device, num_activities, window_size,
                compute_ges=True, exact_ges=False)      # BOS per epoch, GES skipped
            bo_comb = bo['combined']

            lr_scheduler.step(1.0 - bo_comb)
            lr = optimizer.param_groups[0]['lr']
            print(f"[{log_name}] Epoch {epoch+1:4d}  loss={train_loss:.4f}  "
                  f"BO={bo_comb:.4f}  DL={dl_sim:.4f}  NB_F1={nb_f1:.4f}  NB_acc={nb_acc:.4f}  "
                  f"lr={lr:.2e}  len_pred={mean_pred_len:.1f}  len_gt={mean_actual_len:.1f}")

            if bo_comb > best_bo:
                torch.save(model.state_dict(), best_model_path)
                best_bo        = bo_comb
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= PATIENCE:
                    print(f"Early stopping at epoch {epoch+1}.")
                    break

        training_time = time.time() - train_start
    else:
        if not os.path.isfile(best_model_path):
            raise FileNotFoundError(
                f"do_train=False but no saved model found at {best_model_path}")
        print(f"Skipping training — loading existing model → {best_model_path}")
        training_time = 0.0

    # ── Test ──────────────────────────────────────────────────────────────────
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    model.to(device)

    if eval_split == 'val':
        res = _evaluate(model, val_loader, device, num_activities, window_size,
                        compute_ges=True, exact_ges=False)      # BOS on validation, GES skipped
        scores = {'bos': res[15]['combined'], 'dls': res[0]}
        with open(os.path.join(results_dir, 'val_scores.pkl'), 'wb') as f:
            pickle.dump(scores, f)
        print(f"Validation BOS {scores['bos']:.4f}  DLS {scores['dls']:.4f} → {results_dir}/val_scores.pkl")
        return scores

    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

    if not do_eval:
        inference_time = _evaluate(
            model, test_loader, device, num_activities, window_size, do_eval=False)
        print(f"\nTraining time  : {training_time:.1f}s")
        print(f"Inference time : {inference_time:.1f}s")

        inf_csv    = os.path.join(results_dir, 'inference_times.csv')
        inf_fields = ['log', 'method', 'training_time_seconds', 'inference_time_seconds']
        inf_row    = {
            'log':                    log_name,
            'method':                 METHOD_NAME,
            'training_time_seconds':  round(training_time,  2),
            'inference_time_seconds': round(inference_time, 2),
        }
        lock_path = inf_csv + '.lock'
        while True:
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                break
            except FileExistsError:
                time.sleep(0.05)
        try:
            rows = []
            if os.path.isfile(inf_csv):
                with open(inf_csv, newline='') as f:
                    rows = list(csv.DictReader(f))
            updated = False
            for row in rows:
                if row['log'] == log_name and row['method'] == METHOD_NAME:
                    row.update(inf_row)
                    updated = True
                    break
            if not updated:
                rows.append(inf_row)
            with open(inf_csv, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=inf_fields)
                writer.writeheader()
                writer.writerows(rows)
        finally:
            os.remove(lock_path)
        print(f"Inference times saved → {inf_csv}")

        return {'training_time_seconds': training_time,
                'inference_time_seconds': inference_time}

    (dl_sim, _, _,
     nb_f1, nb_acc, first_acc, first_f1, ges,
     nb_tp, nb_fp, nb_fn, nb_tn,
     suf_lens, dl_per_inst_list, ges_vals,
     bo,
     inference_time, evaluation_time) = _evaluate(
        model, test_loader, device, num_activities, window_size,
        compute_ges=True, compute_first_step=True)
    testing_time = inference_time + evaluation_time

    # Macro P/R/F1 over both nb classes (nb=0: TP=tn, FP=fn, FN=fp)
    per_class = []
    for c_tp, c_fp, c_fn in ((nb_tp, nb_fp, nb_fn), (nb_tn, nb_fn, nb_fp)):
        pr = c_tp / max(c_tp + c_fp, 1)
        re = c_tp / max(c_tp + c_fn, 1)
        per_class.append((pr, re, 2 * pr * re / max(pr + re, 1e-8)))
    nb_mp, nb_mr, nb_mf1 = (sum(v) / 2 for v in zip(*per_class))
    # Majority class among the scored ground-truth events
    n1, n0 = nb_tp + nb_fn, nb_fp + nb_tn
    nb_majority_class = 1 if n1 >= n0 else 0
    nb_majority_share = max(n0, n1) / max(n0 + n1, 1)

    print(f"\n{'─'*60}")
    print(f"DL similarity  : {dl_sim:.4f}")
    print(f"GES            : {ges:.4f}")
    print(f"BO order sim   : {bo['order']:.4f}")
    print(f"BO content F1  : {bo['content']:.4f}")
    print(f"BO combined    : {bo['combined']:.4f}")
    print(f"NB F1          : {nb_f1:.4f}")
    print(f"NB accuracy    : {nb_acc:.4f}")
    print(f"NB CM          : TP={nb_tp}  FP={nb_fp}  FN={nb_fn}  TN={nb_tn}")
    print(f"NB macro P/R/F1: {nb_mp:.4f} / {nb_mr:.4f} / {nb_mf1:.4f}")
    print(f"NB majority    : nb={nb_majority_class} ({nb_majority_share:.4f})")
    print(f"First-step F1  : {first_f1:.4f}")
    print(f"First-step acc : {first_acc:.4f}")
    print(f"Training time  : {training_time:.1f}s")
    print(f"Inference time : {inference_time:.1f}s")
    print(f"Evaluation time: {evaluation_time:.1f}s")
    print(f"Testing time   : {testing_time:.1f}s")

    # ── Save results ──────────────────────────────────────────────────────────
    # Same columns as the time models; time columns are left empty (no time outputs).
    csv_path   = os.path.join(results_dir, 'results_suffix_time_gnn.csv')
    fieldnames = ['log', 'model', 'method',
                  'dl_similarity', 'ges_exact', 'bo_order_sim', 'bo_content_f1', 'bo_combined',
                  'ttne_mae_minutes', 'rrt_mae_minutes',
                  'nb_f1', 'nb_accuracy', 'nb_tp', 'nb_fp', 'nb_fn', 'nb_tn',
                  'nb_macro_precision', 'nb_macro_recall', 'nb_macro_f1',
                  'nb_majority_class', 'nb_majority_share',
                  'first_step_f1', 'first_step_accuracy',
                  'training_time_seconds', 'inference_time_seconds',
                  'evaluation_time_seconds', 'testing_time_seconds',
                  'num_trainable_params']
    new_row = {
        'log':                   log_name,
        'model':                 'suffix_gru_nb_v3',
        'method':                METHOD_NAME,
        'dl_similarity':         round(dl_sim,        6),
        'ges_exact':             round(ges,           6),
        'bo_order_sim':          round(bo['order'],       6),
        'bo_content_f1':         round(bo['content'],     6),
        'bo_combined':           round(bo['combined'],    6),
        'ttne_mae_minutes':      '',
        'rrt_mae_minutes':       '',
        'nb_f1':                 round(nb_f1,         6),
        'nb_accuracy':           round(nb_acc,        6),
        'nb_tp':                 nb_tp,
        'nb_fp':                 nb_fp,
        'nb_fn':                 nb_fn,
        'nb_tn':                 nb_tn,
        'nb_macro_precision':    round(nb_mp,         6),
        'nb_macro_recall':       round(nb_mr,         6),
        'nb_macro_f1':           round(nb_mf1,        6),
        'nb_majority_class':     nb_majority_class,
        'nb_majority_share':     round(nb_majority_share, 6),
        'first_step_f1':         round(first_f1,      6),
        'first_step_accuracy':   round(first_acc,     6),
        'training_time_seconds':   round(training_time,   2),
        'inference_time_seconds':  round(inference_time,  2),
        'evaluation_time_seconds': round(evaluation_time, 2),
        'testing_time_seconds':    round(testing_time,    2),
        'num_trainable_params':  num_trainable_params,
    }

    lock_path = csv_path + '.lock'
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            time.sleep(0.05)
    try:
        rows = []
        if os.path.isfile(csv_path):
            with open(csv_path, newline='') as f:
                rows = list(csv.DictReader(f))
        updated = False
        for row in rows:
            if row['log'] == log_name and row['method'] == METHOD_NAME:
                row.update(new_row)
                updated = True
                break
        if not updated:
            rows.append(new_row)
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')  # drops stale columns (e.g. ges_approx)
            writer.writeheader()
            writer.writerows(rows)
    finally:
        os.remove(lock_path)

    print(f"Results saved → {csv_path}")

    pref_lens = [test_data[i].num_nodes for i in range(len(test_data))]
    _by_pref = {}
    _by_suf  = {}
    for plen, slen, dl_val, gval, bo_o, bo_c, bo_x in zip(
            pref_lens, suf_lens, dl_per_inst_list, ges_vals,
            bo['order_vals'], bo['content_vals'], bo['combined_vals']):
        for d, key in ((_by_pref, int(plen)), (_by_suf, int(slen))):
            d.setdefault(key, {'dl': [], 'ges': [],
                               'bo_order': [], 'bo_content': [], 'bo_combined': []})
            d[key]['dl'].append(dl_val)
            d[key]['ges'].append(gval)
            d[key]['bo_order'].append(bo_o)
            d[key]['bo_content'].append(bo_c)
            d[key]['bo_combined'].append(bo_x)
    # [dl, rrt, count, ges, bo_order, bo_content, bo_combined]; rrt is NaN (no time outputs)
    pref_len_dict = {k: [sum(v['dl'])/len(v['dl']), float('nan'),
                         len(v['dl']), sum(v['ges'])/len(v['ges']),
                         sum(v['bo_order'])/len(v['bo_order']),
                         sum(v['bo_content'])/len(v['bo_content']),
                         sum(v['bo_combined'])/len(v['bo_combined'])]
                     for k, v in _by_pref.items()}
    suf_len_dict  = {k: [sum(v['dl'])/len(v['dl']), float('nan'),
                         len(v['dl']), sum(v['ges'])/len(v['ges']),
                         sum(v['bo_order'])/len(v['bo_order']),
                         sum(v['bo_content'])/len(v['bo_content']),
                         sum(v['bo_combined'])/len(v['bo_combined'])]
                     for k, v in _by_suf.items()}
    pref_pkl = os.path.join(results_dir, f'{log_name}_prefix_length_results_dict.pkl')
    suf_pkl  = os.path.join(results_dir, f'{log_name}_suffix_length_results_dict.pkl')
    with open(pref_pkl, 'wb') as f:
        pickle.dump(pref_len_dict, f)
    with open(suf_pkl, 'wb') as f:
        pickle.dump(suf_len_dict, f)
    print(f"Per-length result dicts saved → {results_dir}")

    pred_path = os.path.join(results_dir, f'{log_name}_predictions.pt')
    torch.save(bo['preds'], pred_path)
    print(f"Predictions saved → {pred_path} ({len(bo['preds'])} samples)")

    per_sample_path = os.path.join(results_dir, f'{log_name}_per_sample_metrics.pt')
    torch.save({
        'dl_similarity':    torch.tensor(dl_per_inst_list,   dtype=torch.float32),
        'ges_exact':        torch.tensor(ges_vals,           dtype=torch.float32),
        'bo_order_sim':     torch.tensor(bo['order_vals'], dtype=torch.float32),
        'bo_content_f1':    torch.tensor(bo['content_vals'], dtype=torch.float32),
        'bo_combined':      torch.tensor(bo['combined_vals'], dtype=torch.float32),
        'pref_len':         torch.tensor(pref_lens,          dtype=torch.int64),
        'suf_len':          torch.tensor([s + 1 for s in suf_lens], dtype=torch.int64),
    }, per_sample_path)
    print(f"Per-sample metrics saved → {per_sample_path}")

    return {'dl_similarity': dl_sim, 'ges_exact': ges,
            'nb_f1': nb_f1, 'nb_accuracy': nb_acc}


# ─── Perturbed test-set evaluation ────────────────────────────────────────────
# tag ∈ {prefixflip, prefixrandom}: the prefix's concurrent blocks are
# reordered AFTER the prefix/suffix cut (labels identical to the normal test set).

def _run_eval_variant(log_name: str, results_dir: str, tag: str):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}\nLog : {log_name}  [{tag.upper()} EVAL]\nDevice : {device}\n{'='*60}")

    data_dir  = os.path.join("approach_suffix_v2", 'results_per_log', log_name)
    test_data = torch.load(os.path.join(data_dir, f'test_graphdataset_{tag}.pt'), weights_only=False)

    with open(os.path.join(data_dir, f'{log_name}_cardin_list_prefix.pkl'), 'rb') as f:
        pref_cat_cars = pickle.load(f)
    with open(os.path.join(data_dir, 'tss_index.txt')) as f:
        tss_index = int(f.read())   # column of ts_start in data.x
    window_size    = test_data[0].suffix_act.shape[0]
    num_activities = pref_cat_cars[-1] + 2

    model = GATv2EncoderGRUDecoderNewBlockV3NoTime(
        num_activities=num_activities,
        tss_index=tss_index,
        d_model=D_MODEL,
        dropout=DROPOUT,
        n_gru_layers=N_GRU_LAYERS,
        n_gnn_layers=N_GNN_LAYERS,
        nhead=NHEAD,
    ).to(device)
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    best_model_path = os.path.join(results_dir, f'{log_name}_{METHOD_NAME}.pt')
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    model.to(device)

    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
    (dl_sim, _, _,
     nb_f1, nb_acc, first_acc, first_f1, ges,
     nb_tp, nb_fp, nb_fn, nb_tn,
     suf_lens, dl_per_inst_list, ges_vals,
     bo,
     inference_time, evaluation_time) = _evaluate(
        model, test_loader, device, num_activities, window_size,
        compute_ges=True, compute_first_step=True)
    testing_time = inference_time + evaluation_time

    print(f"\n{'─'*60}")
    print(f"DL similarity  : {dl_sim:.4f}")
    print(f"GES            : {ges:.4f}")
    print(f"BO order sim   : {bo['order']:.4f}")
    print(f"BO content F1  : {bo['content']:.4f}")
    print(f"BO combined    : {bo['combined']:.4f}")
    print(f"NB F1          : {nb_f1:.4f}")
    print(f"NB accuracy    : {nb_acc:.4f}")
    print(f"NB CM          : TP={nb_tp}  FP={nb_fp}  FN={nb_fn}  TN={nb_tn}")
    print(f"First-step F1  : {first_f1:.4f}")
    print(f"First-step acc : {first_acc:.4f}")
    print(f"Testing time   : {testing_time:.1f}s")

    # Same columns as the time models; time columns are left empty (no time outputs).
    csv_path   = os.path.join(results_dir, f'results_suffix_time_gnn_{tag}.csv')
    fieldnames = ['log', 'model', 'method',
                  'dl_similarity', 'ges_exact', 'bo_order_sim', 'bo_content_f1', 'bo_combined',
                  'ttne_mae_minutes', 'rrt_mae_minutes',
                  'nb_f1', 'nb_accuracy', 'nb_tp', 'nb_fp', 'nb_fn', 'nb_tn',
                  'first_step_f1', 'first_step_accuracy',
                  'testing_time_seconds', 'num_trainable_params']
    new_row = {
        'log':                  log_name,
        'model':                'suffix_gru_nb_v3',
        'method':               METHOD_NAME,
        'dl_similarity':        round(dl_sim,       6),
        'ges_exact':            round(ges,          6),
        'bo_order_sim':         round(bo['order'],      6),
        'bo_content_f1':        round(bo['content'],    6),
        'bo_combined':          round(bo['combined'],   6),
        'ttne_mae_minutes':     '',
        'rrt_mae_minutes':      '',
        'nb_f1':                round(nb_f1,        6),
        'nb_accuracy':          round(nb_acc,       6),
        'nb_tp':                nb_tp,
        'nb_fp':                nb_fp,
        'nb_fn':                nb_fn,
        'nb_tn':                nb_tn,
        'first_step_f1':        round(first_f1,     6),
        'first_step_accuracy':  round(first_acc,    6),
        'testing_time_seconds': round(testing_time, 2),
        'num_trainable_params': num_trainable_params,
    }

    lock_path = csv_path + '.lock'
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            time.sleep(0.05)
    try:
        rows = []
        if os.path.isfile(csv_path):
            with open(csv_path, newline='') as f:
                rows = list(csv.DictReader(f))
        updated = False
        for row in rows:
            if row['log'] == log_name and row['method'] == METHOD_NAME:
                row.update(new_row)
                updated = True
                break
        if not updated:
            rows.append(new_row)
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
    finally:
        os.remove(lock_path)

    print(f"Results saved → {csv_path}")

    pref_lens = [test_data[i].num_nodes for i in range(len(test_data))]
    pred_path = os.path.join(results_dir, f'{log_name}_predictions_{tag}.pt')
    torch.save(bo['preds'], pred_path)
    print(f"Predictions saved → {pred_path} ({len(bo['preds'])} samples)")

    per_sample_path = os.path.join(results_dir, f'{log_name}_per_sample_metrics_{tag}.pt')
    torch.save({
        'dl_similarity':    torch.tensor(dl_per_inst_list,   dtype=torch.float32),
        'ges_exact':        torch.tensor(ges_vals,           dtype=torch.float32),
        'bo_order_sim':     torch.tensor(bo['order_vals'], dtype=torch.float32),
        'bo_content_f1':    torch.tensor(bo['content_vals'], dtype=torch.float32),
        'bo_combined':      torch.tensor(bo['combined_vals'], dtype=torch.float32),
        'pref_len':         torch.tensor(pref_lens,          dtype=torch.int64),
        'suf_len':          torch.tensor([s + 1 for s in suf_lens], dtype=torch.int64),
    }, per_sample_path)
    print(f"Per-sample metrics saved → {per_sample_path}")


def run_eval_prefix_flip(log_name: str, results_dir: str):
    _run_eval_variant(log_name, results_dir, 'prefixflip')


def run_eval_prefix_random(log_name: str, results_dir: str):
    _run_eval_variant(log_name, results_dir, 'prefixrandom')


# ─── Entry point ──────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(
        description='Train GATv2 + GRU-decoder new-block v3 model (no time outputs) and evaluate')
    p.add_argument('log_name',    help='Log name (must match results_per_log/<log_name>/)')
    p.add_argument('results_dir', nargs='?', default=None)
    p.add_argument('--run_id',    type=int, default=0)
    p.add_argument('--no_train', action='store_true',
                   help='Skip training and load the saved model for this log / run_id')
    p.add_argument('--no_eval', action='store_true',
                   help='Skip evaluation; only run inference and report its time')
    return p.parse_args()


if __name__ == '__main__':
    args = _parse_args()
    run(args.log_name, args.results_dir, args.run_id,
        do_train=not args.no_train, do_eval=not args.no_eval)
