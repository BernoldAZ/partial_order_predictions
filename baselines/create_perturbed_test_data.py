"""Build perturbed test sets for the tie-breaking perturbation test.

For every log that already has the normal tensors (create_general_data.py),
the SuTraN preprocessing is re-run with the events of each bucket (same
timestamp) of the TEST PREFIXES reversed ('prefixflip') or randomly permuted
with seed 42 ('prefixrandom'). The perturbation is applied after the
prefix/suffix split, so the samples and all labels stay identical; only the
order of tied events inside the test prefixes changes.

The pipeline runs in a throwaway temp directory. Before anything is written,
the script asserts that
  - train / val tensors, the new-block labels and the metadata pickles equal
    the existing ones (the perturbation touches the test prefixes only);
  - the perturbed test set has the same samples and identical suffix tensors
    and labels, and per sample the same prefix rows in the same timestamp
    order, i.e. only rows sharing a timestamp were reordered.
Only results_per_log/<log>/test_tensordataset_<variant>.pt is written.

Evaluate the trained baselines on it with
    python3 run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --test-variant prefixflip
and compare with the normal predictions using eval_instability.py.

Usage (from baselines/):
    python3 create_perturbed_test_data.py                       # all logs with data, both variants
    python3 create_perturbed_test_data.py --logs Sepsis --variants prefixflip

docker run -it --rm --init -v $(pwd):/app ppm-sutran-best python3 create_perturbed_test_data.py
"""

import argparse
import os
import pickle
import tempfile

import numpy as np
import pandas as pd
import torch

from create_general_data import load_log, preprocess_log, infer_feature_columns
from Preprocessing.from_log_to_tensors import log_to_tensors
from run_all_suffix_baselines import EVENT_LOGS, _RESULTS_BASE, _find_log_file, data_exists

CASE_ID = 'case:concept:name'
ACT_LABEL = 'concept:name'
TIMESTAMP = 'time:timestamp'

# Same as create_general_data.construct_datasets defaults
TEST_LEN_SHARE = 0.20
VAL_LEN_SHARE = 0.20
MODE = 'preferred'

VARIANTS = {
    'prefixflip':   dict(flip_prefix_test=True),
    'prefixrandom': dict(random_prefix_test=True),
}

# Outputs of log_to_tensors that the perturbation must not change
UNCHANGED_PT = ['train_new_block_labels.pt', 'val_new_block_labels.pt', 'test_new_block_labels.pt']
UNCHANGED_PKL = ['_cardin_dict.pkl', '_cardin_list_prefix.pkl', '_cardin_list_suffix.pkl',
                 '_num_cols_dict.pkl', '_cat_cols_dict.pkl', '_categ_mapping.pkl',
                 '_train_means_dict.pkl', '_train_std_dict.pkl']


def _perturbed_tensors(log_path, log_name, flags):
    """Re-run steps 1-5 of create_general_data.construct_datasets with the
    perturbation flags, in a temp dir. Returns (train, val, test, num_pref_cat,
    temp results dir contents as {file: object})."""
    log = preprocess_log(load_log(log_path), timestamp_col=TIMESTAMP)
    cat_casefts, num_casefts, cat_eventfts, num_eventfts = infer_feature_columns(
        log, CASE_ID, ACT_LABEL, TIMESTAMP)
    window_size = int(np.percentile(log.groupby(CASE_ID).size(), 98.5))
    ts = pd.to_datetime(log[TIMESTAMP], utc=True)
    durations = log.assign(_ts=ts).groupby(CASE_ID)['_ts'].agg(
        lambda x: (x.max() - x.min()).total_seconds())
    max_days = float(durations.max() / (24 * 3600))

    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            train, val, test, _ = log_to_tensors(
                log, log_name=log_name, start_date=None, start_before_date=None, end_date=None,
                max_days=max_days, test_len_share=TEST_LEN_SHARE, val_len_share=VAL_LEN_SHARE,
                window_size=window_size, mode=MODE, case_id=CASE_ID, act_label=ACT_LABEL,
                timestamp=TIMESTAMP, cat_casefts=cat_casefts, num_casefts=num_casefts,
                cat_eventfts=cat_eventfts, num_eventfts=num_eventfts, outcome=None, **flags)
            out_dir = os.path.join(tmp, 'results_per_log', log_name)
            written = {}
            for f in os.listdir(out_dir):
                p = os.path.join(out_dir, f)
                written[f] = torch.load(p, weights_only=False) if f.endswith('.pt') else pickle.load(open(p, 'rb'))
        finally:
            os.chdir(cwd)
    num_pref_cat = 1 + len(cat_casefts) + len(cat_eventfts)
    return train, val, test, num_pref_cat, written


def _same(a, b):
    """Deep equality for tensors, arrays, tuples/lists and dicts."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b


def _sorted_rows(x):
    """Rows of a 2-D tensor in lexicographic order (for multiset comparison)."""
    for c in reversed(range(x.shape[1])):
        x = x[x[:, c].argsort(stable=True)]
    return x


def _check_and_count(log_name, train, val, test, ref_test, written, num_pref_cat):
    """Assert the perturbation invariants; return the share of test samples whose prefix changed."""
    log_dir = os.path.join(_RESULTS_BASE, log_name)
    for split, data in (('train', train), ('val', val)):
        ref = torch.load(os.path.join(log_dir, f'{split}_tensordataset.pt'))
        assert _same(tuple(data), tuple(ref)), f"{split} tensors changed"
    for f in UNCHANGED_PT:
        assert _same(written[f], torch.load(os.path.join(log_dir, f), weights_only=False)), f"{f} changed"
    for suffix in UNCHANGED_PKL:
        f = log_name + suffix
        assert _same(written[f], pickle.load(open(os.path.join(log_dir, f), 'rb'))), f"{f} changed"

    assert len(test) == len(ref_test)
    for i, (a, b) in enumerate(zip(test, ref_test)):
        assert a.shape == b.shape, f"tensor {i}: shape {a.shape} != {b.shape}"
        if i > num_pref_cat:  # padding mask, suffix tensors and labels
            assert torch.equal(a, b), f"tensor {i} (non-prefix) changed"

    num_cols = written[log_name + '_num_cols_dict.pkl']['prefix_df']
    assert test[num_pref_cat].shape[-1] == len(num_cols)
    tss_col = num_pref_cat + num_cols.index('ts_start')
    tsp_col = num_pref_cat + num_cols.index('ts_prev')
    pad = ref_test[num_pref_cat + 1]  # True = padding
    rows = torch.cat([t.unsqueeze(-1).double() for t in test[:num_pref_cat]]
                     + [test[num_pref_cat].double()], dim=-1)
    ref_rows = torch.cat([t.unsqueeze(-1).double() for t in ref_test[:num_pref_cat]]
                         + [ref_test[num_pref_cat].double()], dim=-1)
    other = [c for c in range(rows.shape[-1]) if c != tsp_col]
    changed = 0
    for n in range(rows.shape[0]):
        keep = ~pad[n]
        r, rr = rows[n][keep], ref_rows[n][keep]
        # same time-since-start sequence: rows only moved within their bucket
        assert torch.equal(r[:, tss_col], rr[:, tss_col]), f"sample {n}: bucket order changed"
        # same multiset of prefix events; the bucket's gap (ts_prev) moves to its new first event
        assert torch.equal(_sorted_rows(r[:, other]), _sorted_rows(rr[:, other])), f"sample {n}: prefix events changed"
        assert torch.equal(r[:, tsp_col].sort().values, rr[:, tsp_col].sort().values), f"sample {n}: gaps changed"
        changed += int(not torch.equal(r, rr))
    return changed / rows.shape[0]


def main(logs, variants):
    for log_name in logs:
        if not data_exists(log_name):
            print(f"[SKIP-NO-DATA] {log_name} - run create_general_data.py first")
            continue
        log_path = _find_log_file(log_name)
        ref_test = torch.load(os.path.join(_RESULTS_BASE, log_name, 'test_tensordataset.pt'))
        for variant in variants:
            out_path = os.path.join(_RESULTS_BASE, log_name, f'test_tensordataset_{variant}.pt')
            if os.path.isfile(out_path):
                print(f"[SKIP] {log_name} | {variant} | already exists")
                continue
            print(f"[RUNNING] {log_name} | {variant}", flush=True)
            train, val, test, num_pref_cat, written = _perturbed_tensors(
                log_path, log_name, VARIANTS[variant])
            share = _check_and_count(log_name, train, val, test, ref_test, written, num_pref_cat)
            torch.save(test, out_path)
            print(f"[DONE] {log_name} | {variant} | {share:.1%} of test prefixes reordered -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--logs", nargs="+", default=EVENT_LOGS)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = parser.parse_args()
    main(args.logs, args.variants)
