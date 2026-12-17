"""Sets2Sets baseline (Hu & He, KDD 2019; authors' code in SETS2SETS/Sets2Sets.py).

Predicts the suffix as a sequence of sets (buckets). The authors' reader, model,
loss, optimizer and training loop (trainIters / train) are used unchanged; this
wrapper adds what our task needs (see spec/SPEC-sets2sets.md):
  - data: SETS2SETS/data_adapter.py writes our train/val/test samples in their
    CSV format; every future ends with an {END} set;
  - training decodes the whole future (their 5-step cap set to the window size);
  - loss weights: their inverse item frequency, counted over the training
    histories AND futures (their main counts histories only, which would give END
    and every activity that never occurs in a prefix weight 0);
  - epoch: the one with the lowest validation loss (their own loss);
  - variable-length decoding (decode below): stop when END is the top-scoring
    item or after the window size; a set holds the items scoring >= tau * max,
    tau chosen on the validation set (max BOS) before any test prediction.

Writes <results_dir>/trained_model.pt (selected encoder + decoder) and
<results_dir>/TEST_SET_RESULTS/ with suffix_acts_decoded.pt, suffix_nb_decoded.pt,
dam_lev_similarity.pt, ges_per_sample.pt, bo_per_sample.pt, averaged_results.pkl, tau.pkl.
"""

import os
import pickle
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import SETS2SETS.Sets2Sets as S2S
from AUTOMATA.data import log_meta
from SETS2SETS.data_adapter import build, write_csvs, round_trip, END
from partial_order_metrics import ges_exact_compute_sample, bucket_order_similarity
from prediction_instability import dl_similarity

GES_WORKERS = 4  # processes for the per-sample exact GES (one CBC ILP each)
TORCH_THREADS = 1  # their training updates one sample at a time: 1 CPU thread was ~50x faster than 16
TAU_GRID = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 ... 0.95


class _NoStep:
    """Optimizer stand-in: lets their train() compute the loss without updating the model."""
    def zero_grad(self):
        pass

    def step(self):
        pass


def _device(t):
    return t.cuda() if S2S.use_cuda else t


def decode(encoder, decoder, history, output_size, end_idx, valid_idx, tau, max_steps):
    """Predicted future sets (item indices) of one history, as their decoding_next_k_step
    (same encoder pass and decoder calls) but with END stop and the tau threshold."""
    with torch.no_grad():
        encoder_hidden = encoder.initHidden()
        input_length = len(history)
        encoder_outputs = _device(torch.zeros(S2S.MAX_LENGTH, encoder.hidden_size))
        history_record = np.zeros(output_size)
        for ei in range(1, input_length - 1):
            for ele in history[ei]:
                history_record[ele] += 1
        history_record = history_record / (input_length - 2)
        for ei in range(1, input_length - 1):
            encoder_output, encoder_hidden = encoder(history[ei], encoder_hidden)
            encoder_outputs[ei - 1] = encoder_output[0][0]

        decoder_input = history[input_length - 2]
        decoder_hidden = last_hidden = encoder_hidden
        sets = []
        for _ in range(max_steps):
            out, decoder_hidden, _ = decoder(decoder_input, decoder_hidden, encoder_outputs,
                                             history_record, last_hidden)
            scores = out[0].cpu()
            top = int(scores.argmax())
            if top == end_idx:
                break
            chosen = [i for i in (scores >= tau * scores[top]).nonzero().view(-1).tolist() if i in valid_idx]
            if not chosen:
                break
            sets.append(chosen)
            decoder_input = chosen
    return sets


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
    return [_to_acts_bits(decode(encoder, decoder, data_chunk[0][k], ctx['output_size'], ctx['end_idx'],
                                 ctx['valid_idx'], tau, ctx['W']), ctx['index_to_token'], ctx['W'])
            for k in keys]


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


def train_eval(log_name, run_id=1, results_dir=None, do_train=True, do_eval=True):
    """Train Sets2Sets on `log_name` (seed = run_id) and evaluate it on the test set."""
    log_dir = os.path.join('results_per_log', log_name)
    backup_path = os.path.abspath(results_dir or os.path.join(log_dir, f"SETS2SETS_results_run{run_id}"))
    os.makedirs(backup_path, exist_ok=True)
    random.seed(run_id)
    np.random.seed(run_id)
    torch.manual_seed(run_id)
    torch.set_num_threads(TORCH_THREADS)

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
    ctx = dict(output_size=output_size, end_idx=dictionary[END], index_to_token=index_to_token, W=W,
               valid_idx={i for tok, i in dictionary.items() if tok != END})
    print(f"Buckets with a repeated activity (kept once in a set): {repeats}")

    model_path = os.path.join(backup_path, 'trained_model.pt')
    training_time = 0.0
    if do_train:
        # ── training: their trainIters, all epochs saved to <backup_path>/models/ ──
        freq = (S2S.get_codes_frequency_no_vector(data_chunk[0], output_size, keys['train'])
                + S2S.get_codes_frequency_no_vector(data_chunk[1], output_size, keys['train']))
        weights = np.where(freq > 0, freq.max() / np.maximum(freq, 1), 0.0)
        S2S.MAX_TRAIN_STEPS = W
        encoder = S2S.EncoderRNN_new(output_size, S2S.hidden_size, S2S.num_layers)
        decoder = S2S.AttnDecoderRNN_new(S2S.hidden_size, output_size, S2S.num_layers, dropout_p=0.1)
        if S2S.use_cuda:
            encoder, decoder = encoder.cuda(), decoder.cuda()
        start = time.time()
        os.makedirs(os.path.join(backup_path, 'models'), exist_ok=True)  # trainIters saves to ./models/
        cwd = os.getcwd()
        os.chdir(backup_path)
        try:
            S2S.trainIters(data_chunk, output_size, encoder, decoder, 'S2S', keys['train'], weights,
                           0, S2S.num_iter)
        finally:
            os.chdir(cwd)

        # ── epoch selection on the validation loss (their loss, no update) ──
        criterion = S2S.custom_MultiLabelLoss_torch()
        val_losses = []
        for epoch in range(S2S.num_iter):
            enc = torch.load(os.path.join(backup_path, 'models', f'encoderS2S_model_epoch{epoch}'), weights_only=False)
            dec = torch.load(os.path.join(backup_path, 'models', f'decoderS2S_model_epoch{epoch}'), weights_only=False)
            val_losses.append(float(np.mean([
                S2S.train(data_chunk[0][k], data_chunk[1][k], enc, dec, weights, _NoStep(), _NoStep(),
                          criterion, output_size, 0) for k in keys['val']])))
        best_epoch = int(np.argmin(val_losses))
        encoder = torch.load(os.path.join(backup_path, 'models', f'encoderS2S_model_epoch{best_epoch}'), weights_only=False)
        decoder = torch.load(os.path.join(backup_path, 'models', f'decoderS2S_model_epoch{best_epoch}'), weights_only=False)
        torch.save({'encoder': encoder, 'decoder': decoder, 'best_epoch': best_epoch, 'val_losses': val_losses},
                   model_path)
        shutil.rmtree(os.path.join(backup_path, 'models'))
        training_time = time.time() - start
        print(f"Selected epoch {best_epoch} (validation loss {val_losses[best_epoch]:.4f})")
    else:
        saved = torch.load(model_path, weights_only=False)
        encoder, decoder = saved['encoder'], saved['decoder']
    encoder.eval()
    decoder.eval()

    # ── tau on the validation set, before any test prediction ──────────────
    results_path = os.path.join(backup_path, "TEST_SET_RESULTS")
    os.makedirs(results_path, exist_ok=True)
    val_truth = _truth(samples, 'val')
    tau_bos = {tau: _mean_bos(_predict(encoder, decoder, data_chunk, keys['val'], ctx, tau), val_truth)
               for tau in TAU_GRID}
    tau = max(TAU_GRID, key=lambda t: tau_bos[t])
    with open(os.path.join(results_path, 'tau.pkl'), 'wb') as f:
        pickle.dump({'tau': tau, 'val_bos_per_tau': tau_bos}, f)
    print(f"tau = {tau} (validation BOS {tau_bos[tau]:.4f})")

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
