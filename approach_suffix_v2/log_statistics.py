"""Event-log statistics of the paper's data table (Section Evaluation, Table 2).

Statistics are computed after the same preprocessing as the training data
(baselines/create_general_data.py): exact duplicate events are dropped and
cases longer than the 98.5th percentile of case length are discarded.
The split columns are read from approach_suffix_v2/split_summary.csv.

Usage (from the repository root, inside the project Docker image):
    from approach_suffix_v2.log_statistics import log_statistics
    log_statistics()

folder_statistics() gives the same table for every log in a folder; there the
split columns are computed directly, without creating the training tensors.
folder_split_figure() plots these splits.
"""
import gzip
import multiprocessing
import os
import sys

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


def _load_streaming(path):
    """Load only case, activity and timestamp, trace by trace.

    pm4py needs too much memory for the largest logs (BPIC 17, BPIC 18). The
    hash over all attributes still identifies exact duplicate events.
    """
    from lxml import etree

    def attributes(element):
        return tuple(sorted((a.get('key'), a.get('value') or '')
                            for a in element.iterdescendants('{*}*') if a.get('key')))

    rows = []
    with (gzip.open if path.lower().endswith('.gz') else open)(path, 'rb') as f:
        for _, trace in etree.iterparse(f, tag='{*}trace', huge_tree=True):
            events = trace.findall('{*}event')
            for event in events:
                trace.remove(event)
            case_attrs = attributes(trace)
            case = dict(case_attrs)['concept:name']
            for event in events:
                attrs = attributes(event)
                values = dict(attrs)
                rows.append((case, sys.intern(values[ACT]), values[TS],
                             hash((case_attrs, attrs))))
            trace.clear()
            while trace.getprevious() is not None:
                del trace.getparent()[0]
    df = pd.DataFrame(rows, columns=[CASE, ACT, TS, 'attributes'])
    # Like pm4py, read the local time as UTC and ignore the offset.
    local = df[TS].str.replace(r'(Z|[+-]\d\d:?\d\d)$', '', regex=True)
    df[TS] = pd.to_datetime(local, utc=True, format='ISO8601')
    return df


def _split(df, window):
    """Return the events of train and val, and the test samples, as in data_creation/create_graph_data.py.

    df holds all cases without duplicate events; like in the training pipeline,
    cases longer than window are only removed after the test split.
    """
    sys.path.insert(0, os.path.join(ROOT, 'approach_suffix_v2', 'data_creation'))
    from Preprocessing.create_benchmarks import trainTestSplit
    from Preprocessing.dataframes_pipeline import sort_log, split_train_val

    df = sort_log(df[[CASE, ACT, TS]])
    train, test, first_prefix = trainTestSplit(df, 0.20, CASE, TS, 'preferred')
    train = train[train.groupby(CASE)[TS].transform('size') <= window]
    test = test[test.groupby(CASE)[TS].transform('size') <= window]
    train, val = split_train_val(train, 0.20, CASE, TS)

    # One sample per bucket, cut after its last event; cases running at the
    # separation time only keep prefixes with an event after it.
    cases = test.groupby(CASE)
    bucket_end = test[TS] != cases[TS].shift(-1)
    first = test[CASE].map(first_prefix).fillna(0)
    samples = test[bucket_end & (cases.cumcount() >= first)]
    return train, val, samples


def _split_counts(df, window):
    train, val, samples = _split(df, window)
    return {'Train': train[CASE].nunique(), 'Val.': val[CASE].nunique(),
            'Test': samples[CASE].nunique(), 'Test samples': len(samples)}


def _file_statistics(path):
    stem = os.path.basename(path).removesuffix('.gz').removesuffix('.xes')
    df = _load_streaming(path)
    window = int(np.percentile(df.groupby(CASE).size(), 98.5))
    row = {'Log': LOGS.get(stem, stem), **_stats(_preprocess(df))}
    row.update(_split_counts(df.drop_duplicates(ignore_index=True), window))
    return row


def _log_paths(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(('.xes', '.xes.gz')))


def folder_statistics(folder, max_workers=4):
    """Return the data table for every .xes/.xes.gz log in folder, sorted by tied cases."""
    with multiprocessing.Pool(max_workers, maxtasksperchild=1) as pool:
        rows = pool.map(_file_statistics, _log_paths(folder), chunksize=1)
    return pd.DataFrame(rows).set_index('Log').sort_values(['Tied cases', 'Tied events'])


def _split_cases(path):
    """Return the log name, start, end and split of its cases, and the test separation time."""
    stem = os.path.basename(path).removesuffix('.gz').removesuffix('.xes')
    df = _load_streaming(path)
    window = int(np.percentile(df.groupby(CASE).size(), 98.5))
    df = df.drop_duplicates(ignore_index=True)
    cases = df.groupby(CASE)[TS].agg(start='min', end='max')
    separation = np.sort(cases['start'].values)[int(len(cases) * 0.80)]
    for split, events in zip(('train', 'val', 'test'), _split(df, window)):
        cases.loc[events[CASE].unique(), 'split'] = split
    cases = cases.dropna(subset='split').sort_values('start')
    for column in ('start', 'end'):
        cases[column] = cases[column].dt.tz_localize(None)
    return LOGS.get(stem, stem), cases.reset_index(drop=True), pd.Timestamp(separation)


def _plot_splits(logs, save_path, max_cases=60, ncols=4):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    colors = {'train': '#5BC0DE', 'val': '#F0AD4E', 'test': '#808080'}
    discarded, kept = '#D9534F', '#5CB85C'

    nrows = -(-len(logs) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.1 * nrows), squeeze=False)
    for ax in axes.flat[len(logs):]:
        ax.axis('off')
    for ax, (name, cases, separation) in zip(axes.flat, logs):
        shown = cases.iloc[np.linspace(0, len(cases) - 1, min(max_cases, len(cases))).astype(int)]
        for y, case in enumerate(shown.itertuples()):
            if case.split == 'test' and case.start < separation:
                bars = [(case.start, separation, discarded), (separation, case.end, kept)]
            else:
                bars = [(case.start, case.end, colors[case.split])]
            for start, end, color in bars:
                # The outline keeps very short cases visible
                ax.barh(y, end - start, left=start, height=0.7, color=color,
                        edgecolor=color, linewidth=1.2)
        ax.axvline(separation, color='black', linestyle='--', linewidth=1.2)
        ax.axvline(cases.loc[cases['split'] == 'val', 'start'].min(), color='dimgrey',
                   linestyle=':', linewidth=1.2)

        # A few outlier timestamps (e.g. 1948 in BPIC 19) would squeeze all other cases
        left, right = cases['start'].quantile(0.02), cases['end'].quantile(0.98)
        margin = 0.03 * (right - left)
        ax.set_xlim(left - margin, right + margin)
        locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.set_yticks([])
        counts = cases['split'].value_counts()
        ax.set_title(f"{name}\n{counts['train']:,} / {counts['val']:,} / {counts['test']:,}",
                     fontsize=10)

    fig.legend(handles=[
        Patch(color=colors['train'], label='Train'),
        Patch(color=colors['val'], label='Validation'),
        Patch(color=colors['test'], label='Test'),
        Patch(color=discarded, label='Overlap: discarded from train'),
        Patch(color=kept, label='Overlap: included in test'),
        Line2D([], [], color='black', linestyle='--', label='Test separation time'),
        Line2D([], [], color='dimgrey', linestyle=':', label='First validation case'),
    ], loc='upper center', ncol=7, fontsize=11, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / (3.1 * nrows)))
    fig.savefig(save_path, dpi=150)
    return fig


def folder_split_figure(folder, save_path, max_workers=4):
    """Plot the train/val/test split of every log in folder, one panel per log.

    Each panel shows up to 60 cases, evenly sampled by start time, and the
    number of train / val / test cases in its title.
    """
    with multiprocessing.Pool(max_workers, maxtasksperchild=1) as pool:
        logs = pool.map(_split_cases, _log_paths(folder), chunksize=1)
    return _plot_splits(sorted(logs, key=lambda log: log[0].lower()), save_path)


if __name__ == '__main__':
    print(log_statistics().to_string())
