"""Bucket-symbol data for the PDFA-bucket baseline, read from the saved tensors.

A bucket (events with the same timestamp) is one symbol: the sorted multiset of
its activity ids, e.g. (3, 3, 7). Everything comes from the tensors written by
create_general_data.py, so the automaton sees exactly the train split the other
baselines train on:

- train cases: the preprocessing cuts prefixes only at bucket boundaries, and the
  first sample of a case (prefix = its first bucket) holds the whole case (prefix,
  suffix activity labels and suffix new-block labels). Asserted: each further
  sample extends the previous prefix by the previous sample's first suffix bucket,
  with the same activity ids in prefix and labels.
- test samples: prefix activities with their buckets (same time since case start
  = same bucket), and the ground-truth suffix (activity labels until END +
  test_new_block_labels.pt).
"""

import os
import pickle

import torch


def _load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def log_meta(log_dir, log_name):
    """Tensor indices and the END token of a log."""
    cat_cols = _load_pkl(os.path.join(log_dir, log_name + '_cat_cols_dict.pkl'))['prefix_df']
    num_cols = _load_pkl(os.path.join(log_dir, log_name + '_num_cols_dict.pkl'))['prefix_df']
    cardin = _load_pkl(os.path.join(log_dir, log_name + '_cardin_dict.pkl'))
    n_cat = len(cat_cols)
    assert cat_cols[-1] == 'concept:name'
    return dict(act_idx=n_cat - 1, num_idx=n_cat, pad_idx=n_cat + 1,
                tss_col=num_cols.index('ts_start'), end_tok=cardin['concept:name'] + 1)


def to_buckets(acts, nb_bits):
    """[(sorted activity ids)] per bucket; nb_bits[i] (i >= 1) opens a new bucket."""
    buckets = []
    for i, (a, b) in enumerate(zip(acts, nb_bits)):
        if i == 0 or b:
            buckets.append([])
        buckets[-1].append(int(a))
    return [tuple(sorted(b)) for b in buckets]


def load_split(log_dir, split, meta):
    """Per sample of `split`: prefix acts, prefix new-bucket bits, true suffix acts, true suffix bits."""
    data = torch.load(os.path.join(log_dir, f'{split}_tensordataset.pt'), weights_only=True)
    nb_labels = torch.load(os.path.join(log_dir, f'{split}_new_block_labels.pt'), weights_only=True)
    acts = data[meta['act_idx']]
    tss = data[meta['num_idx']][:, :, meta['tss_col']]
    pad = data[meta['pad_idx']]
    lbl = data[-1]
    out = []
    for i in range(acts.shape[0]):
        keep = ~pad[i]
        p_acts = acts[i][keep].tolist()
        p_tss = tss[i][keep]
        p_bits = [True] + (p_tss[1:] != p_tss[:-1]).tolist()
        is_end = (lbl[i] == meta['end_tok']).nonzero()
        L = int(is_end[0]) if len(is_end) else lbl.shape[1]
        out.append((p_acts, p_bits, lbl[i, :L].tolist(), (nb_labels[i, :L] > 0.5).tolist()))
    return out


def train_cases(log_dir, meta):
    """Complete train cases as lists of bucket symbols."""
    samples = load_split(log_dir, 'train', meta)
    cases = []
    for i, (p_acts, p_bits, s_acts, s_bits) in enumerate(samples):
        if any(p_bits[1:]):
            # not the first bucket of a case: the previous prefix plus its first suffix bucket
            prev_acts, _, prev_s_acts, prev_s_bits = samples[i - 1]
            k = 1 + (prev_s_bits[1:] + [True]).index(True)
            assert p_acts == prev_acts + prev_s_acts[:k], f"train sample {i} does not extend sample {i - 1}"
            continue
        cases.append(to_buckets(p_acts + s_acts, p_bits + s_bits))
    return cases


def test_samples(log_dir, meta, split='test'):
    """Per sample of `split` (default test): (prefix buckets, true suffix acts, true suffix new-bucket bits)."""
    return [(to_buckets(p_acts, p_bits), s_acts, s_bits)
            for p_acts, p_bits, s_acts, s_bits in load_split(log_dir, split, meta)]
