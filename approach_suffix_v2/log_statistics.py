"""Event-log statistics of the paper's data table (Section Evaluation, Table 2).

Statistics are computed after the same preprocessing as the training data
(baselines/create_general_data.py): exact duplicate events are dropped and
cases longer than the 98.5th percentile of case length are discarded.
The split columns are read from approach_suffix_v2/split_summary.csv.

Usage (from the repository root, inside the project Docker image):
    from approach_suffix_v2.log_statistics import log_statistics
    log_statistics()
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(ROOT, 'baselines', 'Logs')
SPLIT_SUMMARY = os.path.join(ROOT, 'approach_suffix_v2', 'split_summary.csv')

CASE, ACT, TS = 'case:concept:name', 'concept:name', 'time:timestamp'

# file stem -> name in the paper
LOGS = {
    'BPIC15_1': 'BPIC 15.1', 'BPIC15_2': 'BPIC 15.2', 'BPIC15_3': 'BPIC 15.3',
    'BPIC15_4': 'BPIC 15.4', 'BPIC15_5': 'BPIC 15.5',
    'BPI_Challenge_2012_A': 'BPIC 12.A', 'BPI_Challenge_2012_O': 'BPIC 12.O',
    'Sepsis': 'Sepsis',
}


def _load(stem):
    from pm4py.objects.conversion.log import converter
    from pm4py.objects.log.importer.xes import importer as xes_importer
    for ext in ('.xes', '.xes.gz'):
        path = os.path.join(LOG_DIR, stem + ext)
        if os.path.exists(path):
            log = xes_importer.apply(path)
            df = converter.apply(log, variant=converter.Variants.TO_DATA_FRAME)
            df[TS] = pd.to_datetime(df[TS], utc=True)
            return df
    raise FileNotFoundError(f'No .xes or .xes.gz log for {stem} in {LOG_DIR}')


def _preprocess(df):
    """Drop duplicate events and cases longer than the 98.5th percentile."""
    window = int(np.percentile(df.groupby(CASE).size(), 98.5))
    df = df.drop_duplicates(ignore_index=True)
    lengths = df.groupby(CASE).size()
    return df[df[CASE].isin(lengths[lengths <= window].index)]


def _stats(df):
    buckets = df.groupby([CASE, TS])[ACT].agg(lambda a: tuple(sorted(a)))
    sizes = buckets.map(len)
    tied = sizes[sizes >= 2]
    n_cases = df[CASE].nunique()
    return {
        'Cases': n_cases,
        'Events': len(df),
        'Activities': df[ACT].nunique(),
        # distinct sequences of bucket activity multisets
        'Variants': buckets.groupby(level=0).agg(tuple).nunique(),
        'Avg. length': round(len(df) / n_cases, 1),
        'Tied cases': round(tied.index.get_level_values(0).nunique() / n_cases, 2),
        'Tied events': round(tied.sum() / len(df), 2),
        'Bucket size': round(tied.mean(), 2),
    }


def log_statistics(logs=LOGS):
    """Return the data table: one row per log, statistics after preprocessing."""
    split = pd.read_csv(SPLIT_SUMMARY).set_index('log')
    rows = []
    for stem, name in logs.items():
        row = {'Log': name, **_stats(_preprocess(_load(stem)))}
        row.update({'Train': split.at[stem, 'n_train'], 'Val.': split.at[stem, 'n_val'],
                    'Test': split.at[stem, 'n_test'], 'Test samples': split.at[stem, 'test_pairs']})
        rows.append(row)
    return pd.DataFrame(rows).set_index('Log')


if __name__ == '__main__':
    print(log_statistics().to_string())
