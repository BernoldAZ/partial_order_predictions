"""PDFA-bucket baseline: a probabilistic automaton whose symbols are whole buckets.

Learns a Markov chain over bucket symbols with ALERGIA (AALpy) on the complete
train cases and predicts each test suffix greedily as a bucket order (no
threshold needed). Deterministic, so one run per log. See AUTOMATA/.

Writes <results_dir>/TEST_SET_RESULTS/:
    suffix_acts_decoded.pt  (N, W) predicted activities, END from the predicted length on
    suffix_nb_decoded.pt    (N, W) predicted new-bucket bits (1.0 = opens a new bucket)
    dam_lev_similarity.pt, ges_per_sample.pt, bo_per_sample.pt, averaged_results.pkl
    automaton_stats.pkl     #states, #transitions, #bucket symbols, unseen-symbol share, fallback rate
The automaton is not saved (AALpy cannot pickle a Markov chain); learning is
deterministic and takes seconds, so it is always learned again.
With eval_split='val' only <results_dir>/VAL_SET_RESULTS/ is written: the validation
predictions (suffix_acts_decoded.pt, suffix_nb_decoded.pt); used by tune_baselines.py.
"""

import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import torch

from AUTOMATA.data import log_meta, train_cases, test_samples, to_buckets
from AUTOMATA.pdfa import learn, predict, stats
from partial_order_metrics import ges_exact_compute_sample, bucket_order_similarity
from prediction_instability import dl_similarity

GES_WORKERS = 4  # processes for the per-sample exact GES (one CBC ILP each)


def train_eval(log_name, run_id=1, results_dir=None, do_train=True, do_eval=True,
               eval_split='test', hparams=None):
    """Learn the automaton on the train cases of `log_name` and evaluate it on its test set.

    Parameters as in the other TRAIN_EVAL scripts. run_id only names the result
    directory: the learner is deterministic. do_train is accepted for the runner;
    the automaton is learned in any case.
    eval_split='val': write the validation predictions and return (no test prediction).
    hparams: overrides used by tune_baselines.py (key: eps, the ALERGIA merge parameter);
    default None = eps 0.5 (tuned, tuning/best_configs.json).
    """
    hp = dict(hparams or {})
    _unknown = set(hp) - {'eps'}
    assert not _unknown, f"unknown hparams: {_unknown}"
    log_dir = os.path.join('results_per_log', log_name)
    backup_path = results_dir or os.path.join(log_dir, f"PDFA_BUCKET_results_run{run_id}")
    os.makedirs(backup_path, exist_ok=True)
    meta = log_meta(log_dir, log_name)

    train = train_cases(log_dir, meta)
    train_symbols = {b for case in train for b in case}
    start = time.time()
    model = learn(train, eps=hp.get('eps', 0.5))
    training_time = time.time() - start

    if eval_split == 'val':
        val_path = os.path.join(backup_path, "VAL_SET_RESULTS")
        os.makedirs(val_path, exist_ok=True)
        val = test_samples(log_dir, meta, 'val')
        W = torch.load(os.path.join(log_dir, 'val_tensordataset.pt'), weights_only=True)[-1].shape[1]
        acts_t = torch.full((len(val), W), meta['end_tok'], dtype=torch.int64)
        nb_t = torch.zeros((len(val), W), dtype=torch.float32)
        for i, (prefix, _, _) in enumerate(val):
            acts, bits, _ = predict(model, prefix, W)
            acts_t[i, :len(acts)] = torch.tensor(acts, dtype=torch.int64)
            nb_t[i, :len(bits)] = torch.tensor(bits, dtype=torch.float32)
        torch.save(acts_t, os.path.join(val_path, 'suffix_acts_decoded.pt'))
        torch.save(nb_t, os.path.join(val_path, 'suffix_nb_decoded.pt'))
        print(f"Validation-set predictions written to {val_path}")
        return

    results_path = os.path.join(backup_path, "TEST_SET_RESULTS")
    os.makedirs(results_path, exist_ok=True)
    test = test_samples(log_dir, meta)
    W = torch.load(os.path.join(log_dir, 'test_tensordataset.pt'), weights_only=True)[-1].shape[1]

    start = time.time()
    preds = [predict(model, prefix, W) for prefix, _, _ in test]
    inference_time = time.time() - start

    if not do_eval:
        with open(os.path.join(results_path, 'inference_time.pkl'), 'wb') as f:
            pickle.dump({"log": log_name, "model": "PDFA_bucket", "run_id": run_id,
                         "training_time": training_time, "inference_time": inference_time}, f)
        return

    start = time.time()
    end_tok = meta['end_tok']
    acts_t = torch.full((len(test), W), end_tok, dtype=torch.int64)
    nb_t = torch.zeros((len(test), W), dtype=torch.float32)
    po_args, dls = [], []
    for i, ((acts, bits, _), (_, t_acts, t_bits)) in enumerate(zip(preds, test)):
        acts_t[i, :len(acts)] = torch.tensor(acts, dtype=torch.int64)
        nb_t[i, :len(bits)] = torch.tensor(bits, dtype=torch.float32)
        po_args.append((acts, bits, t_acts, t_bits))
        dls.append(dl_similarity(acts, t_acts))  # without END, as POPS and the TTNE baselines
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

    n = len(test)
    avg_results = {
        "DL sim": sum(dls) / n,
        "dls_no_end": True,
        "ges_exact": sum(ges) / n,
        "bo_order_sim": sum(bo_order) / n,
        "bo_content_f1": sum(bo_content) / n,
        "bo_combined": sum(bo_comb) / n,
        # first predicted vs. true activity, END if the suffix is empty (as the other baselines)
        "next_act_accuracy": sum((p[0] or [end_tok])[0] == (t[1] or [end_tok])[0]
                                 for p, t in zip(preds, test)) / n,
        "training_time": training_time,
        "testing_time": inference_time + evaluation_time,
        "inference_time": inference_time,
        "evaluation_time": evaluation_time,
    }
    with open(os.path.join(results_path, 'averaged_results.pkl'), 'wb') as f:
        pickle.dump(avg_results, f)

    test_buckets = [b for _, t_acts, t_bits in test for b in to_buckets(t_acts, t_bits)]
    automaton_stats = {
        **stats(model),
        'n_train_cases': len(train),
        'n_bucket_symbols': len(train_symbols),
        'unseen_symbol_share': sum(b not in train_symbols for b in test_buckets) / max(len(test_buckets), 1),
        'fallback_rate': sum(p[2] for p in preds) / n,
        'empty_prediction_rate': sum(not p[0] for p in preds) / n,
    }
    with open(os.path.join(results_path, 'automaton_stats.pkl'), 'wb') as f:
        pickle.dump(automaton_stats, f)
    print(f"{log_name} | PDFA-bucket | BOS {avg_results['bo_combined']:.4f} GES {avg_results['ges_exact']:.4f} "
          f"DLS {avg_results['DL sim']:.4f} | {automaton_stats}")
