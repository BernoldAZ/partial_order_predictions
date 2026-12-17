"""Write our prefix-suffix samples in the CSV format of the authors' Sets2Sets code.

history.csv / future.csv with columns CUSTOMER_ID, ORDER_NUMBER, MATERIAL_NUMBER:
  CUSTOMER_ID     = sample id, '<split><index>' (tr/va/te), fixed width
  ORDER_NUMBER    = bucket index, fixed width
  MATERIAL_NUMBER = activity id, or END for the final {END} set of every future
history = the prefix buckets (same time since case start = same bucket), future = the
ground-truth suffix buckets + {END}.

Workarounds for the authors' reader (read_claim2vector_embedding_file_no_vector), so
their code stays unchanged:
  - it detects a new set / customer with substring tests (`in`), so all ids have a
    fixed width and start with letters (then substring = equality, and no id is a
    substring of its '-1' marker);
  - it does not close the sequence of the last customer in a file, so a dummy last
    customer (DUMMY_ID, in no split) is appended.
Sets cannot hold an activity twice: such buckets are counted (limitation, see the spec).
"""

import csv
import os

from AUTOMATA.data import load_split, to_buckets

SPLITS = {'train': 'tr', 'val': 'va', 'test': 'te'}
DUMMY_ID = 'zz9999999'
END = 'END'
HEADER = ['CUSTOMER_ID', 'ORDER_NUMBER', 'MATERIAL_NUMBER']


def sample_id(split, i):
    return f"{SPLITS[split]}{i:07d}"


def build(log_dir, meta):
    """{split: [(sample id, prefix buckets, suffix buckets)]} from the tensors."""
    out = {}
    for split in SPLITS:
        out[split] = [(sample_id(split, i), to_buckets(p_acts, p_bits), to_buckets(s_acts, s_bits))
                      for i, (p_acts, p_bits, s_acts, s_bits) in enumerate(load_split(log_dir, split, meta))]
    return out


def write_csvs(samples, out_dir):
    """Write history.csv and future.csv; return the number of buckets holding a repeated activity."""
    os.makedirs(out_dir, exist_ok=True)
    repeats = {'history': 0, 'future': 0}
    with open(os.path.join(out_dir, 'history.csv'), 'w', newline='') as fh, \
         open(os.path.join(out_dir, 'future.csv'), 'w', newline='') as ff:
        wh, wf = csv.writer(fh), csv.writer(ff)
        wh.writerow(HEADER)
        wf.writerow(HEADER)
        for split in SPLITS:
            for sid, prefix, suffix in samples[split]:
                for name, w, buckets in (('history', wh, prefix), ('future', wf, suffix + [(END,)])):
                    for j, bucket in enumerate(buckets):
                        repeats[name] += len(set(bucket)) < len(bucket)
                        for a in bucket:
                            w.writerow([sid, f"{j:04d}", a])
        for w in (wh, wf):
            w.writerow([DUMMY_ID, '0000', END])
    return repeats


def round_trip(samples, data_chunk, index_to_token):
    """Assert that the authors' reader gives back our buckets (as sets) for every sample."""
    for split in SPLITS:
        for sid, prefix, suffix in samples[split]:
            for chunk, buckets in ((0, prefix), (1, suffix + [(END,)])):
                seq = data_chunk[chunk][sid]
                assert list(seq[0]) == [-1] and list(seq[-1]) == [-1], sid
                got = [{index_to_token[int(i)] for i in s} for s in seq[1:-1]]
                want = [{str(a) for a in b} for b in buckets]
                assert got == want, (sid, chunk, got, want)
