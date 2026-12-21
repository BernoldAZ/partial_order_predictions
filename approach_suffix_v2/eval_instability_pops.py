#!/usr/bin/env python
"""Perturbation test for POPS v3: how much do the predictions change when only the
order of tied events in the test prefixes changes? (spec/SPEC-pops-v3.md,
spec/SPEC-perturbation-test.md; POPS counterpart of baselines/eval_instability.py,
same columns.)

For every (log, model, run, variant) with both
    <results_subdir>/run_N/<log>_predictions.pt            (run_all_suffix.py)
    <results_subdir>/run_N/<log>_predictions_<variant>.pt  (run_eval_flipped.py / run_eval_random.py)
the two predictions are compared with prediction_instability.instability, over all
samples and over the samples whose prefix was actually reordered (node activities
of the perturbed test graph differ from the normal one). BOS / GES / DLS against the
ground truth come from <log>_per_sample_metrics[_<variant>].pt.
The graph variant (suffix_v3) sees a bucket as a set, so its instability should be 0.
Output: instability_summary_pops.csv.

Usage (from the repo root, after the v3 runs and their prefixflip / prefixrandom evals):
    docker run -it --rm --init -v $(pwd):/workspace ml-jupyter-gpu python approach_suffix_v2/eval_instability_pops.py
"""

import os
import sys

import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'models_v2'))
from prediction_instability import instability  # noqa: E402
from run_all_suffix import EVENT_LOGS, MODEL_CONFIGS  # noqa: E402

MODELS = {'suffix_v3_seq': 'test_seqgraphdataset', 'suffix_v3_block_seq': 'test_seqgraphdataset',
          'suffix_v3': 'test_graphdataset'}
VARIANTS = ('prefixflip', 'prefixrandom')
SUMMARY_CSV = os.path.join(HERE, 'instability_summary_pops.csv')


def perturbed_samples(log_name, data_file, variant):
    """Per test sample: True if the perturbed prefix graph lists its activities in another order."""
    d = os.path.join(HERE, 'results_per_log', log_name)
    a = torch.load(os.path.join(d, f'{data_file}.pt'), weights_only=False)
    b = torch.load(os.path.join(d, f'{data_file}_{variant}.pt'), weights_only=False)
    assert len(a) == len(b)
    return [not torch.equal(x.cat_x[:, -1], y.cat_x[:, -1]) for x, y in zip(a, b)]


def scores(path):
    """Mean BOS / GES / DLS; the whole-bucket models save no per-sample DLS (NaN)."""
    m = torch.load(path, weights_only=True)
    return {'bos': float(m['bo_combined'].mean()), 'ges': float(m['ges_exact'].mean()),
            'dls': float(m['dl_similarity'].mean()) if 'dl_similarity' in m else float('nan')}


def main():
    rows = []
    for model, data_file in MODELS.items():
        model_dir = os.path.join(HERE, MODEL_CONFIGS[model]['results_subdir'])
        if not os.path.isdir(model_dir):
            continue
        for run_name in sorted(os.listdir(model_dir)):
            run_dir = os.path.join(model_dir, run_name)
            for log_name in EVENT_LOGS:
                for variant in VARIANTS:
                    path_b = os.path.join(run_dir, f'{log_name}_predictions_{variant}.pt')
                    if not os.path.isfile(path_b):
                        continue
                    pred_a = torch.load(os.path.join(run_dir, f'{log_name}_predictions.pt'), weights_only=False)
                    pred_b = torch.load(path_b, weights_only=False)
                    pert = perturbed_samples(log_name, data_file, variant)
                    idx_p = [i for i, p in enumerate(pert) if p]
                    idx_u = [i for i, p in enumerate(pert) if not p]
                    inst = instability(pred_a, pred_b)
                    inst_p = instability([pred_a[i] for i in idx_p], [pred_b[i] for i in idx_p]) if idx_p else {}
                    inst_u = instability([pred_a[i] for i in idx_u], [pred_b[i] for i in idx_u]) if idx_u else {}
                    s_a = scores(os.path.join(run_dir, f'{log_name}_per_sample_metrics.pt'))
                    s_b = scores(os.path.join(run_dir, f'{log_name}_per_sample_metrics_{variant}.pt'))
                    row = {'log': log_name, 'model': model, 'run': int(run_name.split('_')[-1]),
                           'variant': variant, 'perturbed_share': len(idx_p) / len(pert),
                           **inst,
                           **{f'{k}_perturbed_only': v for k, v in inst_p.items()},
                           # should be 0: the input of these samples is identical
                           'changed_share_unperturbed': inst_u.get('changed_share', 0.0)}
                    for m in ('bos', 'ges', 'dls'):
                        row.update({f'{m}_normal': s_a[m], f'{m}_perturbed': s_b[m],
                                    f'{m}_delta': s_b[m] - s_a[m]})
                    print(f"{log_name} | {model} | {run_name} | {variant} | perturbed {row['perturbed_share']:.1%} "
                          f"| changed {inst['changed_share']:.1%} | dBOS {row['bos_delta']:+.4f} "
                          f"dGES {row['ges_delta']:+.4f} dDLS {row['dls_delta']:+.4f}")
                    rows.append(row)
    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False)
    print(f'wrote {SUMMARY_CSV} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
