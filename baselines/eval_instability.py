"""Perturbation test: how much do the baselines' predictions change when only the
order of tied events in the test prefixes changes?

For every (log, model, run, variant) with both
    <model>_results_runN/TEST_SET_RESULTS/          (normal test set)
    <model>_results_runN/TEST_SET_RESULTS_<variant>/ (run_all_suffix_baselines.py --test-variant)
    <model>_results_runN/VAL_SET_RESULTS/           (run_all_suffix_baselines.py --eval-split val)
the predictions are bucketed with the same theta_val rule as the main results
(eval_ttne_partial_order_val.py) and compared:
  - prediction instability between the two predictions (prediction_instability.py),
    over all samples and over the samples whose prefix was actually reordered;
  - BOS, exact GES and DLS against the ground truth, normal vs. perturbed, and their delta.

Scores of the normal test set are read from TEST_SET_RESULTS/po_ttne_val_results.pkl
when it exists; the perturbed scores are cached in
TEST_SET_RESULTS_<variant>/po_ttne_val_results.pkl.
Output: instability_summary.csv.

Usage (from baselines/):
    python3 create_perturbed_test_data.py
    python3 run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --test-variant prefixflip
    python3 run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --test-variant prefixrandom
    python3 eval_instability.py
"""

import argparse
import math
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from eval_ttne_partial_order import MODELS, load_pkl
from eval_ttne_partial_order_val import (calibrate_theta, build_po_args, load_test,
                                         score_test, log_context, run_dirs)
from prediction_instability import instability
from run_all_suffix_baselines import EVENT_LOGS

VARIANTS = ("prefixflip", "prefixrandom")
SUMMARY_CSV = "instability_summary.csv"


def perturbed_samples(log_dir, variant):
    """Bool per test sample: True if the variant's input differs from the normal test input."""
    a = torch.load(os.path.join(log_dir, 'test_tensordataset.pt'), weights_only=True)
    b = torch.load(os.path.join(log_dir, f'test_tensordataset_{variant}.pt'), weights_only=True)
    diff = torch.zeros(a[0].shape[0], dtype=torch.bool)
    for x, y in zip(a, b):
        diff |= (x != y).reshape(x.shape[0], -1).any(dim=1)
    return diff


def bucketed_predictions(test_path, c, theta):
    """[(acts, nb_bits)] per sample, bucketed with theta."""
    acts, sec, pred_lens, act_lbl, lbl_lens = load_test(test_path, c['mean_std_ttne'], c['end_tok'])
    po_args, _ = build_po_args(acts, sec, pred_lens, act_lbl, lbl_lens, c['nb_labels'], theta)
    return [(p_acts, p_nb) for p_acts, p_nb, _, _ in po_args]


def scores(pool, chunksize, desc, test_path, c, theta):
    """BOS / GES of the theta_val bucketing (cached) and mean DLS of the run."""
    out_path = os.path.join(test_path, 'po_ttne_val_results.pkl')
    if os.path.isfile(out_path):
        res = load_pkl(out_path)
        # float32 vs float64 rounding of the same quantile (NumPy versions differ) is not a mismatch
        assert math.isclose(res['X'], theta, rel_tol=1e-6), f"{out_path}: cached theta {res['X']} != {theta}"
    else:
        res = score_test(pool, chunksize, desc, test_path, c['mean_std_ttne'], c['end_tok'],
                         theta, c['q'], c['nb_labels'])
        with open(out_path, 'wb') as f:
            pickle.dump(res, f)
    dls = float(torch.load(os.path.join(test_path, 'dam_lev_similarity.pt'), weights_only=True,
                                 map_location='cpu').mean())   # saved from the GPU
    return {'bos': res['bo_combined'], 'ges': res['ges_exact'], 'dls': dls}


def main(workers, chunksize):
    rows = []
    pool = ProcessPoolExecutor(max_workers=workers)
    log_ctx = {name: c for name in EVENT_LOGS if (c := log_context(name)) is not None}

    for run_id in run_dirs(log_ctx):
        for model_name, dir_base in MODELS.items():
            for log_name, c in log_ctx.items():
                run_dir = os.path.join(c['log_dir'], f"{dir_base}_run{run_id}")
                test_path = os.path.join(run_dir, 'TEST_SET_RESULTS')
                val_path = os.path.join(run_dir, 'VAL_SET_RESULTS')
                for variant in VARIANTS:
                    var_path = os.path.join(run_dir, f'TEST_SET_RESULTS_{variant}')
                    if not os.path.isfile(os.path.join(var_path, 'suffix_ttne_preds.pt')):
                        continue
                    tag = f"{log_name} | {model_name} | run {run_id} | {variant}"
                    if not (os.path.isfile(os.path.join(test_path, 'suffix_ttne_preds.pt'))
                            and os.path.isfile(os.path.join(val_path, 'suffix_ttne_preds.pt'))):
                        print(f"{tag} | TEST_SET_RESULTS or VAL_SET_RESULTS missing, skipped")
                        continue

                    theta = calibrate_theta(val_path, c['mean_std_ttne'], c['end_tok'], c['q'])
                    pred_a = bucketed_predictions(test_path, c, theta)
                    pred_b = bucketed_predictions(var_path, c, theta)
                    pert = perturbed_samples(c['log_dir'], variant).tolist()
                    idx_p = [i for i, p in enumerate(pert) if p]
                    idx_u = [i for i, p in enumerate(pert) if not p]
                    inst = instability(pred_a, pred_b)
                    inst_p = instability([pred_a[i] for i in idx_p], [pred_b[i] for i in idx_p]) if idx_p else {}
                    inst_u = instability([pred_a[i] for i in idx_u], [pred_b[i] for i in idx_u]) if idx_u else {}

                    s_a = scores(pool, chunksize, f"{tag} | normal", test_path, c, theta)
                    s_b = scores(pool, chunksize, f"{tag} | perturbed", var_path, c, theta)

                    row = {'log': log_name, 'model': model_name, 'run': run_id, 'variant': variant,
                           'theta_seconds': theta, 'perturbed_share': len(idx_p) / len(pert),
                           **inst,
                           **{f'{k}_perturbed_only': v for k, v in inst_p.items()},
                           # should be 0: the input of these samples is identical
                           'changed_share_unperturbed': inst_u.get('changed_share', 0.0)}
                    for m in ('bos', 'ges', 'dls'):
                        row.update({f'{m}_normal': s_a[m], f'{m}_perturbed': s_b[m],
                                    f'{m}_delta': s_b[m] - s_a[m]})
                    print(f"{tag} | perturbed {row['perturbed_share']:.1%} | changed "
                          f"{inst['changed_share']:.1%} ({row.get('changed_share_perturbed_only', 0):.1%} of perturbed) "
                          f"| dBOS {row['bos_delta']:+.4f} dGES {row['ges_delta']:+.4f} dDLS {row['dls_delta']:+.4f}")
                    rows.append(row)

    pool.shutdown()
    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False)
    print(f"Summary written to {SUMMARY_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="processes scoring samples in parallel (default: all cores)")
    parser.add_argument("--chunksize", type=int, default=4,
                        help="samples sent to a worker per task (default: 4)")
    args = parser.parse_args()
    main(args.workers, args.chunksize)
