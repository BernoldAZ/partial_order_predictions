"""Sets2Sets baseline (Hu & He, KDD 2019; authors' code in SETS2SETS/Sets2Sets.py).

Predicts the suffix as a sequence of sets (buckets). The authors' reader, model
modules, loss and optimizer settings are used; training and decoding run batched
on the GPU (SETS2SETS/batched.py, tested against their per-sample code in
SETS2SETS/test_batched.py). This wrapper adds what our task needs (see
spec/SPEC-sets2sets.md):
  - data: SETS2SETS/data_adapter.py writes our train/val/test samples in their
    CSV format; every future ends with an {END} set;
  - training decodes the whole future (their 5-step cap set to the window size);
  - loss weights: their inverse item frequency, counted over the training
    histories AND futures (their main counts histories only, which would give END
    and every activity that never occurs in a prefix weight 0);
  - epoch: the one with the lowest validation loss (their own loss);
  - attention over W slots with the padded slots masked (their code: 1000 slots,
    unmasked), as all baselines pad to the window size;
  - variable-length decoding (batched.decode): stop when END is the top-scoring
    item or after the window size; a set holds the items scoring >= tau * max,
    tau chosen on the validation set (max BOS) before any test prediction.

Writes <results_dir>/trained_model.pt (selected encoder + decoder) and
<results_dir>/TEST_SET_RESULTS/ with suffix_acts_decoded.pt, suffix_nb_decoded.pt,
dam_lev_similarity.pt, ges_per_sample.pt, bo_per_sample.pt, averaged_results.pkl, tau.pkl.
With eval_split='val' only <results_dir>/VAL_SET_RESULTS/ is written: tau.pkl and the validation
predictions at tau (suffix_acts_decoded.pt, suffix_nb_decoded.pt); used by tune_baselines.py.
"""

import os
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import SETS2SETS.Sets2Sets as S2S
from SETS2SETS import batched
from AUTOMATA.data import log_meta
from SETS2SETS.data_adapter import build, write_csvs, round_trip, END
from partial_order_metrics import ges_exact_compute_sample, bucket_order_similarity
from prediction_instability import dl_similarity

GES_WORKERS = 4  # processes for the per-sample exact GES (one CBC ILP each)
BATCH_SIZE = 64    # training samples per update (their code: 1)
DECODE_BATCH = 512 # samples per batch for the validation loss and decoding
USE_GPU = True
TAU_GRID = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 ... 0.95


def _to_acts_bits(sets, index_to_token, max_events):
    """Sets of item indices -> (acts, new-bucket bits); activities of a set in id order."""
    acts, bits = [], []
    for s in sets:
        bucket = sorted(int(index_to_token[i]) for i in s)[: max_events - len(acts)]
        acts += bucket
        bits += [True] + [False] * (len(bucket) - 1)
        if len(acts) >= max_events:
            break
    return acts, bits


def _predict(encoder, decoder, data_chunk, keys, ctx, tau):
    sets = batched.decode(encoder, decoder, [data_chunk[0][k][1:-1] for k in keys], ctx['output_size'],
                          ctx['end_idx'], ctx['valid_mask'], tau, ctx['W'], ctx['device'], DECODE_BATCH)
    return [_to_acts_bits(s, ctx['index_to_token'], ctx['W']) for s in sets]


def _truth(samples, split):
    """(acts, bits) of the ground-truth suffix per sample."""
    out = []
    for _, _, suffix in samples[split]:
        acts = [a for b in suffix for a in b]
        bits = [x for b in suffix for x in [True] + [False] * (len(b) - 1)]
        out.append((acts, bits))
    return out


def _mean_bos(preds, truth):
    return float(np.mean([bucket_order_similarity(p_a, p_b, t_a, t_b)[2]
                          for (p_a, p_b), (t_a, t_b) in zip(preds, truth)]))


def train_eval(log_name, run_id=1, results_dir=None, do_train=True, do_eval=True,
               eval_split='test', hparams=None):
    """Train Sets2Sets on `log_name` (seed = run_id) and evaluate it on the test set.

    eval_split='val': choose tau, write the validation predictions and return (no test prediction).
    hparams: overrides used by tune_baselines.py (keys: hidden_size, learning_rate, batch_size);
    default None = the authors' values (hidden_size, learning_rate) and BATCH_SIZE.
    """
    hp = dict(hparams or {})
    _unknown = set(hp) - {'hidden_size', 'learning_rate', 'batch_size'}
    assert not _unknown, f"unknown hparams: {_unknown}"
    hidden_size = hp.get('hidden_size', S2S.hidden_size)
    learning_rate = hp.get('learning_rate', S2S.learning_rate)
    batch_size = hp.get('batch_size', BATCH_SIZE)
    log_dir = os.path.join('results_per_log', log_name)
    backup_path = os.path.abspath(results_dir or os.path.join(log_dir, f"SETS2SETS_results_run{run_id}"))
    os.makedirs(backup_path, exist_ok=True)
    random.seed(run_id)
    np.random.seed(run_id)
    torch.manual_seed(run_id)
    device = 'cuda' if USE_GPU and torch.cuda.is_available() else 'cpu'

    # ── data in the authors' format ─────────────────────────────────────────
    meta = log_meta(log_dir, log_name)
    samples = build(log_dir, meta)
    data_dir = os.path.join(backup_path, 'data') + os.sep
    repeats = write_csvs(samples, data_dir)
    files = ['history.csv', 'future.csv']
    data_chunk, output_size, _ = S2S.read_claim2vector_embedding_file_no_vector(data_dir, files)
    dictionary = S2S.generate_dictionary_BA(data_dir, files, ['MATERIAL_NUMBER'])[0]['MATERIAL_NUMBER']
    index_to_token = {i: tok for tok, i in dictionary.items()}
    round_trip(samples, data_chunk, index_to_token)
    keys = {split: [sid for sid, _, _ in samples[split]] for split in samples}
    W = torch.load(os.path.join(log_dir, 'test_tensordataset.pt'), weights_only=True)[-1].shape[1]
    valid_idx = {i for tok, i in dictionary.items() if tok != END}
    valid_mask = torch.zeros(output_size, dtype=torch.bool)
    valid_mask[list(valid_idx)] = True
    ctx = dict(output_size=output_size, end_idx=dictionary[END], index_to_token=index_to_token, W=W,
               valid_mask=valid_mask, device=device)
    print(f"Buckets with a repeated activity (kept once in a set): {repeats}")

    model_path = os.path.join(backup_path, 'trained_model.pt')
    training_time = 0.0
    if do_train:
        freq = (S2S.get_codes_frequency_no_vector(data_chunk[0], output_size, keys['train'])
                + S2S.get_codes_frequency_no_vector(data_chunk[1], output_size, keys['train']))
        weights = np.where(freq > 0, freq.max() / np.maximum(freq, 1), 0.0)
        encoder = S2S.EncoderRNN_new(output_size, hidden_size, S2S.num_layers).to(device)
        # attention over W slots (all baselines pad to the window size; their code: MAX_LENGTH = 1000)
        decoder = S2S.AttnDecoderRNN_new(hidden_size, output_size, S2S.num_layers, dropout_p=0.1,
                                         max_length=W).to(device)
        split = {sp: ([data_chunk[0][k][1:-1] for k in keys[sp]], [data_chunk[1][k][1:-1] for k in keys[sp]])
                 for sp in ('train', 'val')}
        start = time.time()
        print(f"Batched training on {device}, batch size {batch_size}")
        best_epoch, val_losses = batched.train(encoder, decoder, split['train'], split['val'], weights,
                                               output_size, device, S2S.num_iter, batch_size, W,
                                               lr=learning_rate)
        training_time = time.time() - start
        torch.save({'encoder': encoder.cpu(), 'decoder': decoder.cpu(), 'best_epoch': best_epoch,
                    'val_losses': val_losses}, model_path)
        print(f"Selected epoch {best_epoch} (validation loss {val_losses[best_epoch]:.4f})")
    else:
        saved = torch.load(model_path, weights_only=False)
        encoder, decoder = saved['encoder'], saved['decoder']
    encoder, decoder = encoder.to(device), decoder.to(device)
    encoder.eval()
    decoder.eval()

    # ── tau on the validation set, before any test prediction ──────────────
    results_path = os.path.join(backup_path, "TEST_SET_RESULTS" if eval_split == 'test' else "VAL_SET_RESULTS")
    os.makedirs(results_path, exist_ok=True)
    val_truth = _truth(samples, 'val')
    tau_bos = {tau: _mean_bos(_predict(encoder, decoder, data_chunk, keys['val'], ctx, tau), val_truth)
               for tau in TAU_GRID}
    tau = max(TAU_GRID, key=lambda t: tau_bos[t])
    with open(os.path.join(results_path, 'tau.pkl'), 'wb') as f:
        pickle.dump({'tau': tau, 'val_bos_per_tau': tau_bos}, f)
    print(f"tau = {tau} (validation BOS {tau_bos[tau]:.4f})")

    if eval_split == 'val':
        preds = _predict(encoder, decoder, data_chunk, keys['val'], ctx, tau)
        acts_t = torch.full((len(preds), W), meta['end_tok'], dtype=torch.int64)
        nb_t = torch.zeros((len(preds), W), dtype=torch.float32)
        for i, (acts, bits) in enumerate(preds):
            acts_t[i, :len(acts)] = torch.tensor(acts, dtype=torch.int64)
            nb_t[i, :len(bits)] = torch.tensor(bits, dtype=torch.float32)
        torch.save(acts_t, os.path.join(results_path, 'suffix_acts_decoded.pt'))
        torch.save(nb_t, os.path.join(results_path, 'suffix_nb_decoded.pt'))
        print(f"Validation-set predictions written to {results_path}")
        return

    # ── test ────────────────────────────────────────────────────────────────
    start = time.time()
    preds = _predict(encoder, decoder, data_chunk, keys['test'], ctx, tau)
    inference_time = time.time() - start
    if not do_eval:
        with open(os.path.join(results_path, 'inference_time.pkl'), 'wb') as f:
            pickle.dump({"log": log_name, "model": "Sets2Sets", "run_id": run_id,
                         "training_time": training_time, "inference_time": inference_time}, f)
        return

    start = time.time()
    end_tok = meta['end_tok']
    truth = _truth(samples, 'test')
    n = len(preds)
    acts_t = torch.full((n, W), end_tok, dtype=torch.int64)
    nb_t = torch.zeros((n, W), dtype=torch.float32)
    po_args, dls = [], []
    for i, ((acts, bits), (t_acts, t_bits)) in enumerate(zip(preds, truth)):
        acts_t[i, :len(acts)] = torch.tensor(acts, dtype=torch.int64)
        nb_t[i, :len(bits)] = torch.tensor(bits, dtype=torch.float32)
        po_args.append((acts, bits, t_acts, t_bits))
        dls.append(dl_similarity(acts + [end_tok], t_acts + [end_tok]))  # with END, as the other baselines
    with ProcessPoolExecutor(max_workers=GES_WORKERS) as pool:
        ges = list(pool.map(ges_exact_compute_sample, po_args, chunksize=4))
    bo_order, bo_content, bo_comb = (list(v) for v in zip(*[bucket_order_similarity(*a) for a in po_args]))
    evaluation_time = time.time() - start

    torch.save(acts_t, os.path.join(results_path, 'suffix_acts_decoded.pt'))
    torch.save(nb_t, os.path.join(results_path, 'suffix_nb_decoded.pt'))
    torch.save(torch.tensor(dls, dtype=torch.float32), os.path.join(results_path, 'dam_lev_similarity.pt'))
    torch.save(torch.tensor(ges, dtype=torch.float32), os.path.join(results_path, 'ges_per_sample.pt'))
    torch.save({'bo_order_sim':  torch.tensor(bo_order,   dtype=torch.float32),
                'bo_content_f1': torch.tensor(bo_content, dtype=torch.float32),
                'bo_combined':   torch.tensor(bo_comb,    dtype=torch.float32)},
               os.path.join(results_path, 'bo_per_sample.pt'))
    avg_results = {
        "DL sim": sum(dls) / n,
        "ges_exact": sum(ges) / n,
        "bo_order_sim": sum(bo_order) / n,
        "bo_content_f1": sum(bo_content) / n,
        "bo_combined": sum(bo_comb) / n,
        "training_time": training_time,
        "testing_time": inference_time + evaluation_time,
        "inference_time": inference_time,
        "evaluation_time": evaluation_time,
        "num_trainable_params": sum(p.numel() for m in (encoder, decoder) for p in m.parameters() if p.requires_grad),
        "tau": tau,
        "repeated_activity_buckets": repeats,
    }
    with open(os.path.join(results_path, 'averaged_results.pkl'), 'wb') as f:
        pickle.dump(avg_results, f)
    print(f"{log_name} | Sets2Sets | run {run_id} | BOS {avg_results['bo_combined']:.4f} "
          f"GES {avg_results['ges_exact']:.4f} DLS {avg_results['DL sim']:.4f} | tau {tau}")
