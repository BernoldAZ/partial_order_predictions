"""Sensitivity of the baselines' BOS / GES to the bucketing threshold theta.

For every (log, model, run) the test predictions are bucketed with a grid of
thresholds (suffix event j >= 1 joins the bucket of event j-1 when its
predicted TTNE in seconds is <= theta):
  r = 0.00, 0.05, ..., 0.95   theta = r-quantile of the model's predicted VALIDATION gaps
  zero                        theta = 0 (only gaps predicted as exactly 0 are merged)
  val                         theta = theta_val of eval_ttne_partial_order_val.py
                              (q-quantile, q = share of tied events in the train suffixes)
The best theta on test (an upper bound for the baselines) is the row with the
highest score per (log, model, run); it is picked in the analysis step, not here.

Output: theta_sweep.csv with one row per (log, model, run, point).
BOS only by default; --metrics bos,ges also computes the exact GES (slow).

Needs VAL_SET_RESULTS/ (run_all_suffix_baselines.py --eval-split val).
Run from the baselines/ folder.

docker run -it --rm --init -v $(pwd):/app ppm-sutran-best python3 eval_ttne_theta_sweep.py --workers 20
docker run -it --rm --init -v $(pwd):/app ppm-sutran-best python3 eval_ttne_theta_sweep.py --workers 20 --metrics bos,ges
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from eval_ttne_partial_order import MODELS
from eval_ttne_partial_order_val import (load_predictions, pooled_gaps, theta_from_quantile,
                                         build_po_args, load_test, log_context, run_dirs)
from partial_order_metrics import ges_exact_compute_sample, bucket_order_similarity
from run_all_suffix_baselines import EVENT_LOGS

SWEEP_CSV = "theta_sweep.csv"
R_GRID = [round(0.05 * k, 2) for k in range(20)]  # 0.00 .. 0.95


def _bos_sample(args):
    return bucket_order_similarity(*args)


def thresholds(val_gaps, q):
    """[(point, r, theta)] for the grid, theta = 0 and theta_val."""
    points = [(f"r={r:.2f}", r, float(np.quantile(val_gaps, r)) if len(val_gaps) else -np.inf)
              for r in R_GRID]
    points.append(("zero", np.nan, 0.0))
    points.append(("val", q, theta_from_quantile(val_gaps, q)))
    return points


def main(workers, chunksize, metrics):
    rows = []
    pool = ProcessPoolExecutor(max_workers=workers)
    log_ctx = {name: c for name in EVENT_LOGS if (c := log_context(name)) is not None}

    for run_id in run_dirs(log_ctx):
        for model_name, dir_base in MODELS.items():
            for log_name, c in log_ctx.items():
                run_dir = os.path.join(c['log_dir'], f"{dir_base}_run{run_id}")
                test_path = os.path.join(run_dir, 'TEST_SET_RESULTS')
                val_path = os.path.join(run_dir, 'VAL_SET_RESULTS')
                if not (os.path.isfile(os.path.join(test_path, 'suffix_ttne_preds.pt'))
                        and os.path.isfile(os.path.join(val_path, 'suffix_ttne_preds.pt'))):
                    continue

                # thresholds come from the validation predictions only
                _, val_sec, val_lens = load_predictions(val_path, c['mean_std_ttne'], c['end_tok'])
                points = thresholds(pooled_gaps(val_sec, val_lens), c['q'])

                test = load_test(test_path, c['mean_std_ttne'], c['end_tok'])
                for point, r, theta in points:
                    po_args, frac_conc = build_po_args(*test, c['nb_labels'], theta)
                    bo = list(pool.map(_bos_sample, po_args, chunksize=64))
                    row = {'log': log_name, 'model': model_name, 'run': run_id, 'point': point,
                           'r': r, 'theta_seconds': theta, 'frac_concurrent_pred': frac_conc,
                           'bo_order_sim':  float(np.mean([b[0] for b in bo])),
                           'bo_content_f1': float(np.mean([b[1] for b in bo])),
                           'bo_combined':   float(np.mean([b[2] for b in bo])),
                           'ges_exact':     np.nan}
                    if 'ges' in metrics:
                        row['ges_exact'] = float(np.mean(list(
                            pool.map(ges_exact_compute_sample, po_args, chunksize=chunksize))))
                    rows.append(row)
                    print(f"{log_name} | {model_name} | run {run_id} | {point:>6} | "
                          f"theta={theta:.1f}s BOS={row['bo_combined']:.4f} GES={row['ges_exact']:.4f}")

    pool.shutdown()
    pd.DataFrame(rows).to_csv(SWEEP_CSV, index=False)
    print(f"Sweep written to {SWEEP_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="processes scoring samples in parallel (default: all cores)")
    parser.add_argument("--chunksize", type=int, default=4,
                        help="samples per worker task for the exact GES (default: 4)")
    parser.add_argument("--metrics", default="bos",
                        help="'bos' (default) or 'bos,ges' (adds the exact GES, slow)")
    args = parser.parse_args()
    main(args.workers, args.chunksize, args.metrics.split(","))
