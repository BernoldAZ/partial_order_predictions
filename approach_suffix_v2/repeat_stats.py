#!/usr/bin/env python
"""Repeated activities inside buckets, per log (spec/SPEC-pops-v3.md, A1).

A bucket is a set of events of one case with the same timestamp. v2's readout
(attention pooling = weighted average) cannot tell {A, B} from {A, A, B, B}; this
statistic says how often a bucket contains an activity more than once.

Per log:
  - log level (raw log, all cases): buckets of size >= 2, and the share of them
    that contain a repeated activity;
  - test samples (results_per_log/<log>/test_graphdataset.pt, the samples POPS is
    tested on): how many have such a bucket in the prefix, in the prefix's last
    bucket, in the suffix, and in prefix or suffix.
Prefix buckets = components of the intra-bucket edges (the only edges present in
both directions); suffix buckets = new_block_label, the first suffix event always
opening a bucket (as in build_block_targets / partial_order_metrics). A bucket cut
by the prefix/suffix boundary is therefore counted as two parts, as the model sees it.

Writes repeat_stats.csv (one row per log). Logs without test_graphdataset.pt are
reported and skipped.

Usage (from the repo root):
    docker run -it --rm --init -v $(pwd):/workspace ml-jupyter-gpu python approach_suffix_v2/repeat_stats.py
"""

import os
import sys

import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'data_creation'))
from create_graph_data import load_log, preprocess_log  # noqa: E402

LOGS = ['BPIC15_1', 'BPIC15_2', 'BPIC15_3', 'BPIC15_4', 'BPIC15_5',
        'Sepsis', 'BPI_Challenge_2012_A', 'BPI_Challenge_2012_O']
LOG_FILES = {name: name + ('.xes.gz' if name.startswith('BPI_Challenge') else '.xes') for name in LOGS}
CASE_ID, ACT, TS = 'case:concept:name', 'concept:name', 'time:timestamp'
OUT_CSV = os.path.join(HERE, 'repeat_stats.csv')


def has_repeat(acts):
    return len(acts) != len(set(acts))


def log_level(log_name):
    """Buckets of size >= 2 in the raw log and the number of them with a repeated activity."""
    log = preprocess_log(load_log(os.path.join(HERE, 'Logs', LOG_FILES[log_name])))
    g = log.groupby([CASE_ID, TS])[ACT].agg(['size', 'nunique'])
    big = g[g['size'] >= 2]
    return len(big), int((big['nunique'] < big['size']).sum())


def prefix_buckets(data):
    """Activity lists of the prefix buckets (components of the bidirectional edges)."""
    k = data.cat_x.shape[0]
    parent = list(range(k))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = set(map(tuple, data.edge_index.t().tolist()))
    for u, v in edges:
        if (v, u) in edges:
            parent[find(u)] = find(v)
    acts = data.cat_x[:, -1].tolist()
    buckets = {}
    for i in range(k):
        buckets.setdefault(find(i), []).append(acts[i])
    last = {find(i) for i in data.last_block_mask.nonzero().flatten().tolist()}
    assert len(last) == 1, 'last_block_mask is not one bucket'
    return list(buckets.values()), buckets[last.pop()]


def suffix_buckets(data, end_token):
    """Activity lists of the suffix buckets (END and padding excluded)."""
    buckets = []
    for t, (a, nb) in enumerate(zip(data.act_label_seq.tolist(), data.new_block_label.tolist())):
        if a == 0 or a == end_token:
            break
        if t == 0 or nb > 0.5:
            buckets.append([])
        buckets[-1].append(a)
    return buckets


def test_level(test_data):
    end_token = max(int(d.act_label_seq.max()) for d in test_data)
    n = {'pref': 0, 'last': 0, 'suf': 0, 'any': 0}
    for d in test_data:
        pref, last = prefix_buckets(d)
        p = any(has_repeat(b) for b in pref)
        s = any(has_repeat(b) for b in suffix_buckets(d, end_token))
        n['pref'] += p
        n['last'] += has_repeat(last)
        n['suf'] += s
        n['any'] += p or s
    return n


def main():
    rows = []
    for log_name in LOGS:
        path = os.path.join(HERE, 'results_per_log', log_name, 'test_graphdataset.pt')
        if not os.path.isfile(path):
            print(f'{log_name}: no {path}, skipped')
            continue
        n_big, n_rep = log_level(log_name)
        test_data = torch.load(path, weights_only=False)
        n = test_level(test_data)
        N = len(test_data)
        rows.append({'log': log_name,
                     'buckets_ge2': n_big, 'buckets_ge2_with_repeat': n_rep,
                     'share_buckets_ge2_with_repeat': n_rep / n_big if n_big else 0.0,
                     'test_samples': N,
                     'test_prefix_repeat': n['pref'], 'test_last_bucket_repeat': n['last'],
                     'test_suffix_repeat': n['suf'], 'test_any_repeat': n['any'],
                     'share_test_any_repeat': n['any'] / N})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f'wrote {OUT_CSV} ({len(rows)} logs)')


if __name__ == '__main__':
    main()
