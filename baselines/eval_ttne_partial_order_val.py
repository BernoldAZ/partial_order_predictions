"""GES / bucket-order evaluation of the TTNE-predicting baselines, with the
bucketing threshold calibrated on the VALIDATION set.

Same rule as eval_ttne_partial_order.py: suffix event j >= 1 joins the bucket
of event j-1 when its predicted TTNE (in seconds) is <= theta, otherwise it
opens a new bucket. The difference is how theta is chosen:
  eval_ttne_partial_order.py      theta = q-quantile of the predicted TEST gaps
  eval_ttne_partial_order_val.py  theta = q-quantile of the predicted VALIDATION gaps
with q = fraction of tied events in the train suffixes. No test-set quantity is
used to choose theta.

Needs the validation predictions in <model>_results_runN/VAL_SET_RESULTS/,
written by:  python3 run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --eval-split val

Output per run: TEST_SET_RESULTS/po_ttne_val_results.pkl (same layout as
po_ttne_results.pkl, 'X' = theta in seconds) and the summary po_ttne_val_summary.csv.
Read them with results_collector.get_suffix_baseline_results(..., po_source="ttne_val").

Run from the baselines/ folder (relative results_per_log/ paths).

docker run -it --rm --init -v $(pwd):/app ppm-sutran-best python3 eval_ttne_partial_order_val.py --workers 20 --chunksize 1
"""

import argparse
import glob
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from eval_ttne_partial_order import MODELS, load_pkl, end_positions, train_concurrency_rate, _score_sample
from run_all_suffix_baselines import EVENT_LOGS

SUMMARY_CSV = "po_ttne_val_summary.csv"


def load_predictions(res_path, mean_std_ttne, end_tok):
    """Predicted activities, predicted TTNE in seconds, and predicted suffix lengths."""
    acts = torch.load(os.path.join(res_path, 'suffix_acts_decoded.pt'), weights_only=True)
    ttne = torch.load(os.path.join(res_path, 'suffix_ttne_preds.pt'), weights_only=True)
    sec = torch.clamp(ttne * mean_std_ttne[1] + mean_std_ttne[0], min=0).numpy()
    return acts, sec, end_positions(acts, end_tok)


def pooled_gaps(sec, pred_lens):
    """Predicted gaps of suffix events 1..END-1, pooled over all samples."""
    gaps = [sec[i, 1:pl] for i, pl in enumerate(pred_lens)]
    return np.concatenate(gaps) if gaps else np.empty(0)


def theta_from_quantile(gaps, q):
    """q-quantile of the gaps; -inf (no merging) when q = 0 or there are no gaps."""
    return float(np.quantile(gaps, q)) if q > 0 and len(gaps) else -np.inf


def calibrate_theta(val_path, mean_std_ttne, end_tok, q):
    """theta from the validation predictions only."""
    assert os.path.basename(os.path.normpath(val_path)) == 'VAL_SET_RESULTS', val_path
    _, sec, pred_lens = load_predictions(val_path, mean_std_ttne, end_tok)
    return theta_from_quantile(pooled_gaps(sec, pred_lens), q)


def build_po_args(acts, sec, pred_lens, act_lbl, lbl_lens, nb_labels, theta):
    """(pred acts, pred new-bucket bits, true acts, true bits) per sample, and the
    fraction of predicted suffix events (after the first) that join a bucket."""
    po_args, n_conc, n_gaps = [], 0, 0
    for i, (pl, al) in enumerate(zip(pred_lens, lbl_lens)):
        nb_pred = [True] + (sec[i, 1:pl] > theta).tolist()
        n_conc += pl - sum(nb_pred[:pl])
        n_gaps += max(pl - 1, 0)
        po_args.append((acts[i, :pl].tolist(), nb_pred[:pl],
                        act_lbl[i, :al].tolist(),
                        (nb_labels[i, :al] > 0.5).tolist()))
    return po_args, (n_conc / n_gaps if n_gaps else 0.0)


def load_test(test_path, mean_std_ttne, end_tok):
    """Test predictions plus ground-truth activities and their lengths."""
    acts, sec, pred_lens = load_predictions(test_path, mean_std_ttne, end_tok)
    act_lbl = torch.load(os.path.join(test_path, 'labels.pt'), weights_only=True)[-1]
    return acts, sec, pred_lens, act_lbl, end_positions(act_lbl, end_tok)


def score_test(pool, chunksize, desc, test_path, mean_std_ttne, end_tok, theta, q, nb_labels):
    """Exact GES and BOS of the test predictions bucketed with a given theta."""
    acts, sec, pred_lens, act_lbl, lbl_lens = load_test(test_path, mean_std_ttne, end_tok)
    po_args, frac_conc = build_po_args(acts, sec, pred_lens, act_lbl, lbl_lens, nb_labels, theta)

    ges, bo_order, bo_content, bo_comb = (
        list(v) for v in zip(*tqdm(pool.map(_score_sample, po_args, chunksize=chunksize),
                                   total=len(po_args), desc=desc)))

    return {
        'X': theta,
        'q': q,
        'frac_concurrent_pred': frac_conc,
        'ges_exact':     float(np.mean(ges)),
        'bo_order_sim':  float(np.mean(bo_order)),
        'bo_content_f1': float(np.mean(bo_content)),
        'bo_combined':   float(np.mean(bo_comb)),
        'per_sample': {
            'ges':         torch.tensor(ges,        dtype=torch.float32),
            'bo_order':    torch.tensor(bo_order,   dtype=torch.float32),
            'bo_content':  torch.tensor(bo_content, dtype=torch.float32),
            'bo_combined': torch.tensor(bo_comb,    dtype=torch.float32),
        },
    }


def log_context(log_name):
    """Per-log quantities shared by all models and runs; None if the log has no data."""
    log_dir = os.path.join('results_per_log', log_name)
    if not os.path.isfile(os.path.join(log_dir, 'test_new_block_labels.pt')):
        return None
    means = load_pkl(os.path.join(log_dir, log_name + '_train_means_dict.pkl'))
    stds = load_pkl(os.path.join(log_dir, log_name + '_train_std_dict.pkl'))
    end_tok = load_pkl(os.path.join(log_dir, log_name + '_cardin_dict.pkl'))['concept:name'] + 1
    return dict(
        log_dir=log_dir,
        mean_std_ttne=[means['timeLabel_df'][0], stds['timeLabel_df'][0]],
        end_tok=end_tok,
        q=train_concurrency_rate(log_dir, end_tok),
        nb_labels=torch.load(os.path.join(log_dir, 'test_new_block_labels.pt'), weights_only=True),
    )


def run_dirs(log_ctx):
    """Sorted run ids found for any model of any log."""
    return sorted({int(p.rsplit('_run', 1)[-1])
                   for c in log_ctx.values() for dir_base in MODELS.values()
                   for p in glob.glob(os.path.join(c['log_dir'], f"{dir_base}_run*"))})


def main(workers, chunksize):
    rows = []
    pool = ProcessPoolExecutor(max_workers=workers)
    log_ctx = {name: c for name in EVENT_LOGS if (c := log_context(name)) is not None}

    # Order: run -> model -> log
    for run_id in run_dirs(log_ctx):
        for model_name, dir_base in MODELS.items():
            for log_name, c in log_ctx.items():
                run_dir = os.path.join(c['log_dir'], f"{dir_base}_run{run_id}")
                test_path = os.path.join(run_dir, 'TEST_SET_RESULTS')
                val_path = os.path.join(run_dir, 'VAL_SET_RESULTS')
                if not os.path.isfile(os.path.join(test_path, 'suffix_ttne_preds.pt')):
                    continue
                if not os.path.isfile(os.path.join(val_path, 'suffix_ttne_preds.pt')):
                    print(f"{log_name} | {model_name} | run {run_id} | no VAL_SET_RESULTS, skipped "
                          f"(run run_all_suffix_baselines.py --eval-split val first)")
                    continue
                out_path = os.path.join(test_path, 'po_ttne_val_results.pkl')
                if os.path.isfile(out_path):
                    res = load_pkl(out_path)  # already computed: reuse for the summary
                    print(f"{log_name} | {model_name} | run {run_id} | already done, skipped")
                else:
                    # theta is fixed from the validation set before any test prediction is read
                    theta = calibrate_theta(val_path, c['mean_std_ttne'], c['end_tok'], c['q'])
                    res = score_test(pool, chunksize, f"{log_name} | {model_name} | run {run_id}",
                                     test_path, c['mean_std_ttne'], c['end_tok'], theta, c['q'],
                                     c['nb_labels'])
                    with open(out_path, 'wb') as f:
                        pickle.dump(res, f)
                print(f"{log_name} | {model_name} | run {run_id} | theta_val={res['X']:.1f}s "
                      f"q={c['q']:.3f} GES={res['ges_exact']:.4f} BOS={res['bo_combined']:.4f}")
                rows.append({'log': log_name, 'model': model_name, 'run': run_id,
                             **{k: v for k, v in res.items() if k != 'per_sample'}})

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
