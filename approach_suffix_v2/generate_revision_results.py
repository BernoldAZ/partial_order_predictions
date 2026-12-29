#!/usr/bin/env python
"""Revision results (spec/SPEC-results-analysis.md, V2): main table, suffix-length figure and
instability table. Significance tests: significance_tests.py revision-main.

Main table (new Table 7): BOS / GES / DLS per approach per log, mean over the seeds found on disk
(unrounded), best per log in bold (oracle excluded), average ranks (lower is better; average ranks
for ties, on unrounded values). Baselines' BOS/GES with the threshold calibrated on validation
(po_ttne_val_results.pkl); PDFA-bucket and Sets2Sets predict buckets natively.

Instability table: share of changed predictions and BOS between normal and perturbed predictions,
over the samples whose prefix was reordered, mean ± std over seeds. ED-LSTM / SEP-LSTM / SuTraN from
baselines/instability_summary.csv. PDFA-bucket, Sets2Sets and POPS are 0 by construction: their input has no
order within a bucket (a set per bucket; POPS: the prefix graph), so reordering tied events leaves it unchanged.

Checks: per log every approach has the same test samples (count; suffix lengths of POPS and the
TTNE baselines equal); per-sample means equal the stored averages.

Usage (from the repo root):
    docker run --rm --init -v $(pwd):/workspace -w /workspace ml-jupyter-gpu \
        python approach_suffix_v2/generate_revision_results.py
Outputs: approach_suffix_v2/revision_results/
    paper:       main_table_compact.tex, ablation_compact.tex, instability_compact.tex, ges_by_length.pdf,
                 cost_table.tex
    supplement:  main_table.tex, instability_changed.tex, instability_bos_between.tex, ges_bos_5_logs.pdf,
                 bos_by_length.pdf
    data:        main_table.csv, cost_table.csv, instability.csv
"""

import os
import pickle
import warnings
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
import torch
from scipy.stats import friedmanchisquare, rankdata

BASELINES_ROOT = 'baselines/results_per_log'
POPS_SUB = 'approach_suffix_v2/results_time_gatv2_gru_nb_v3_actnb'
POPS_CSV = 'results_suffix_time_gnn.csv'
# ablation table: row name -> results dir (POPS first, then POPS with one component replaced)
ABLATION_SUBS = {'POPS': POPS_SUB,
                 'Set-seq encoder': 'approach_suffix_v2/results_time_setseq_gru_nb_v3',
                 'Whole-bucket decoder': 'approach_suffix_v2/results_time_gatv2_gru_block_v3'}
ORACLE_SUB = 'approach_suffix_v2/results_oracle_sequential'
INSTABILITY_BASELINES = 'baselines/instability_summary.csv'
OUT_DIR = 'approach_suffix_v2/revision_results'
RUNS = [1, 2, 3, 4, 5]  # missing runs are skipped

LOGS = {
    'BPIC15_1': 'BPIC 15.1', 'BPIC15_2': 'BPIC 15.2', 'BPIC15_3': 'BPIC 15.3',
    'BPIC15_4': 'BPIC 15.4', 'BPIC15_5': 'BPIC 15.5',
    'BPI_Challenge_2012_A': 'BPIC 12.A', 'BPI_Challenge_2012_O': 'BPIC 12.O', 'Sepsis': 'Sepsis',
}
# approach -> result-dir base under <BASELINES_ROOT>/<log>/
TTNE_BASELINES = {'ED-LSTM': 'ED_LSTM_results', 'SEP-LSTM': 'SEP_LSTM_results', 'SuTraN': 'SUTRAN_NDA_results'}
NATIVE_BASELINES = {'PDFA-bucket': 'PDFA_BUCKET_results', 'Sets2Sets': 'SETS2SETS_results'}
MODELS = [*TTNE_BASELINES, *NATIVE_BASELINES, 'POPS']  # ranked approaches, in column order
ORACLE = 'Oracle'
METRICS = ['bos', 'ges', 'dls']
PAPER_METRICS = ['bos', 'ges']  # per-log and ablation tables; DLS only in the compact main table and the CSV
TOL = 1e-5  # per-sample mean vs. stored average (POPS CSV is rounded to 6 decimals)

# instability_summary*.csv model names -> approach
INSTABILITY_NAMES = {'ED-LSTM': 'ED-LSTM', 'SEP-LSTM': 'SEP-LSTM', 'SuTraN (NDA)': 'SuTraN'}
ZERO_BY_CONSTRUCTION = ['PDFA-bucket', 'Sets2Sets', 'POPS']
VARIANTS = {'prefixflip': 'flip', 'prefixrandom': 'random'}

# Suffix-length figure: the five logs of the old figure; plot-module keys -> approach
FIGURE_LOGS = ['BPIC15_3', 'BPIC15_5', 'BPI_Challenge_2012_A', 'BPI_Challenge_2012_O', 'Sepsis']
FIGURE_BASELINES = {'ED_LSTM': 'ED-LSTM', 'SEP_LSTM': 'SEP-LSTM', 'SuTraN': 'SuTraN',
                    'PDFA_bucket': 'PDFA-bucket', 'Sets2Sets': 'Sets2Sets'}
FIGURE_POPS_KEY = 'GATv2_GRU'

# Compact paper versions: the five BPIC 15 logs form one group
BPIC15_LOGS = [log for log in LOGS if log.startswith('BPIC15')]
LOG_GROUPS = {'BPIC 15': BPIC15_LOGS, 'BPIC 12.A': ['BPI_Challenge_2012_A'],
              'BPIC 12.O': ['BPI_Challenge_2012_O'], 'Sepsis': ['Sepsis']}
ALPHA = 0.05
BIN_WIDTH = 5     # suffix-length bins of BPIC 15 in the compact figure (length 0 is its own bin)
MIN_SAMPLES = 10  # a compact panel ends before the first length (bin) with fewer test samples


# ── Loading ─────────────────────────────────────────────────────────────────

def _tensor(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def _pickle(path):
    # the pickles hold torch tensors; unpickling them triggers an irrelevant FutureWarning
    with open(path, 'rb') as f, warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        return pickle.load(f)


def _check_means(df, ref, what):
    for m in METRICS:
        diff = abs(float(df[m].mean()) - float(ref[m]))
        assert diff < TOL, f'{what}: per-sample mean {m} differs from the stored average by {diff:.2e}'


def load_baseline_run(log, model, run):
    """Per-sample scores of one baseline run, or None if the run does not exist."""
    base = TTNE_BASELINES.get(model) or NATIVE_BASELINES[model]
    d = os.path.join(BASELINES_ROOT, log, f'{base}_run{run}', 'TEST_SET_RESULTS')
    if not os.path.isfile(os.path.join(d, 'averaged_results.pkl')):
        return None
    avg = _pickle(os.path.join(d, 'averaged_results.pkl'))
    dls = _tensor(os.path.join(d, 'dam_lev_similarity.pt')).float().numpy()
    if model in TTNE_BASELINES:
        po_path = os.path.join(d, 'po_ttne_val_results.pkl')
        if not os.path.isfile(po_path):
            print(f'  [MISSING] {log} {model} run {run}: po_ttne_val_results.pkl')
            return None
        po = _pickle(po_path)
        ges = po['per_sample']['ges'].float().numpy()
        bos = po['per_sample']['bo_combined'].float().numpy()
        suf_len = (_tensor(os.path.join(d, 'suf_len.pt')) - 1).numpy()  # suf_len.pt counts END
        ref = {'bos': po['bo_combined'], 'ges': po['ges_exact'], 'dls': avg['DL sim']}
    else:
        ges = _tensor(os.path.join(d, 'ges_per_sample.pt')).float().numpy()
        bos = _tensor(os.path.join(d, 'bo_per_sample.pt'))['bo_combined'].float().numpy()
        suf_len = np.full(len(dls), np.nan)  # not saved; filled in from the TTNE baselines
        ref = {'bos': avg['bo_combined'], 'ges': avg['ges_exact'], 'dls': avg['DL sim']}
    df = pd.DataFrame({'sample': np.arange(len(dls)), 'suf_len': suf_len, 'bos': bos, 'ges': ges, 'dls': dls})
    _check_means(df, ref, f'{log} {model} run {run}')
    return df


def load_pops_run(log, run):
    d = os.path.join(POPS_SUB, f'run_{run}')
    path = os.path.join(d, f'{log}_per_sample_metrics.pt')
    if not os.path.isfile(path):
        return None
    m = _tensor(path)
    df = pd.DataFrame({'sample': np.arange(len(m['bo_combined'])),
                       'suf_len': (m['suf_len'] - 1).numpy(),  # stored as s + 1
                       'bos': m['bo_combined'].float().numpy(), 'ges': m['ges_exact'].float().numpy(),
                       'dls': m['dl_similarity'].float().numpy()})
    row = pd.read_csv(os.path.join(d, POPS_CSV)).set_index('log').loc[log]
    _check_means(df, {'bos': row['bo_combined'], 'ges': row['ges_exact'], 'dls': row['dl_similarity']},
                 f'{log} POPS run {run}')
    return df


def load_all():
    """Long per-sample DataFrame (log, model, run, sample, suf_len, bos, ges, dls) of all ranked
    approaches; alignment asserted per log."""
    parts = []
    for log in LOGS:
        for model in MODELS:
            found = []
            for run in RUNS:
                df = load_pops_run(log, run) if model == 'POPS' else load_baseline_run(log, model, run)
                if df is not None:
                    parts.append(df.assign(log=log, model=model, run=run))
                    found.append(run)
            if not found:
                print(f'  [MISSING] {log} {model}: no runs')
            else:
                print(f'  {log:22s} {model:12s} runs {found}')
    data = pd.concat(parts, ignore_index=True)

    for log, g in data.groupby('log'):
        counts = g.groupby(['model', 'run']).size()
        assert counts.nunique() == 1, f'{log}: different test sample counts\n{counts}'
        with_len = g.dropna(subset=['suf_len'])
        lens = with_len.pivot_table(index='sample', columns=['model', 'run'], values='suf_len')
        assert (lens.nunique(axis=1) == 1).all(), f'{log}: suffix lengths differ between approaches'
        ref = lens.iloc[:, 0]
        idx = data['log'] == log
        data.loc[idx, 'suf_len'] = data.loc[idx, 'sample'].map(ref).values
        print(f'  {log:22s} aligned: {counts.iloc[0]} test samples, {len(counts)} (approach, run) pairs')
    data['suf_len'] = data['suf_len'].astype(int)
    return data


def load_oracle():
    """Oracle-Sequential scores per log (run 1, deterministic)."""
    df = pd.read_csv(os.path.join(ORACLE_SUB, 'run_1', POPS_CSV)).set_index('log')
    return df.rename(columns={'bo_combined': 'bos', 'ges_exact': 'ges', 'dl_similarity': 'dls'})[METRICS]


# ── Main table ──────────────────────────────────────────────────────────────

def seed_means(data):
    """Per (log, model): mean / std over the seeds of the per-run means, and the number of runs."""
    per_run = data.groupby(['log', 'model', 'run'])[METRICS].mean()
    g = per_run.groupby(['log', 'model'])
    return g.mean(), g.std(ddof=1), g.size().rename('runs')


def average_ranks(means):
    """Average rank per (model, metric) over the logs; rank 1 = best, ties get average ranks."""
    ranks = {}
    for m in METRICS:
        table = means[m].unstack('model').reindex(index=list(LOGS), columns=MODELS)
        if table.isna().any().any():
            print(f'  [WARNING] {m}: missing values, ranks not computed\n{table[table.isna().any(axis=1)]}')
            ranks[m] = pd.Series(np.nan, index=MODELS)
            continue
        r = np.vstack([rankdata(-row) for row in table.to_numpy()])
        ranks[m] = pd.Series(r.mean(axis=0), index=MODELS)
    return pd.DataFrame(ranks)


def main_table_latex(means, stds, oracle, ranks):
    """Paper table: BOS and GES (mean ± std over seeds) per approach per log, average ranks."""
    def cell(log, model, m):
        if model == ORACLE:
            return f'{oracle.loc[log, m]:.2f}'
        v = means[m].get((log, model), np.nan)
        if np.isnan(v):
            return '--'
        s = stds[m].get((log, model), np.nan)
        best = max(round(means[m].get((log, x), -1), 2) for x in MODELS)
        val = f'\\textbf{{{v:.2f}}}' if round(v, 2) == best else f'{v:.2f}'
        return val if np.isnan(s) else f'{val}$\\pm${s:.2f}'

    def rank_cell(model, m):
        # average ranks are multiples of 1/(2·#logs): round half up, as in the old paper (1.375 -> 1.38)
        v = ranks.loc[model, m]
        if np.isnan(v):
            return '--'
        s = str(Decimal(str(v)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
        return f'\\textbf{{{s}}}' if v == ranks[m].min() else s

    cols = [ORACLE, *MODELS]
    names = {ORACLE: 'Seq.\\ oracle', 'PDFA-bucket': 'Automaton'}
    lines = [
        r'\begin{table*}[t]',
        r'\caption{BOS and GES per approach and log, mean $\pm$ std over five seeds (the automaton and the '
        r'sequential oracle are deterministic), best per log in bold (oracle excluded), and average ranks '
        r'over the logs (lower is better).}',
        r'\label{tab:overallresults}',
        r'\centering',
        r'\small',
        r'\setlength{\tabcolsep}{2.5pt}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{l' + 'cc' * len(cols) + '}',
        r'\toprule',
        ' & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{names.get(c, c)}}}' for c in cols) + r' \\',
        ' '.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(cols))),
        'Log & ' + ' & '.join(['BOS & GES'] * len(cols)) + r' \\',
        r'\midrule',
    ]
    for log, name in LOGS.items():
        cells = [cell(log, c, m) for c in cols for m in PAPER_METRICS]
        lines.append(f'{name} & ' + ' & '.join(cells) + r' \\')
    lines.append(r'\midrule')
    lines.append('Avg.\\ rank & -- & -- & ' + ' & '.join(rank_cell(c, m) for c in MODELS for m in PAPER_METRICS)
                 + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'}', r'\end{table*}']
    return '\n'.join(lines) + '\n'


def nemenyi_vs_pops(means, metric):
    """Nemenyi p-values of POPS vs each approach; empty if the Friedman test is not significant."""
    import scikit_posthocs as sp
    table = means[metric].unstack('model').loc[list(LOGS), MODELS].to_numpy()
    if friedmanchisquare(*table.T).pvalue >= ALPHA:
        return {}
    pmat = sp.posthoc_nemenyi_friedman(table).to_numpy()
    return dict(zip(MODELS, pmat[MODELS.index('POPS')]))


def compact_main_table_latex(means, oracle, ranks):
    """Single-column paper table: per approach and metric the mean over the logs, the average rank,
    and on how many logs POPS wins / loses against it (unrounded seed means)."""
    pvals = {m: nemenyi_vs_pops(means, m) for m in METRICS}
    lines = [
        r'\begin{table}[t]',
        r'\caption{Mean score, average rank (lower is better), and wins/losses of POPS against '
        r'each approach (W/L) over the eight logs. Best in bold, oracle excluded. $^\dagger$: '
        r'significantly different from POPS (Nemenyi test).}',
        r'\label{tab:overallresults_compact}',
        r'\centering',
        r'\footnotesize',
        r'\setlength{\tabcolsep}{1.8pt}',
        r'\begin{tabular}{@{}lcclcclccl@{}}',
        r'\toprule',
        r' & \multicolumn{3}{c}{BOS} & \multicolumn{3}{c}{GES} & \multicolumn{3}{c}{DLS} \\',
        r'\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(l){8-10}',
        r'Approach & Mean & Rank & W/L & Mean & Rank & W/L & Mean & Rank & W/L \\',
        r'\midrule',
    ]
    for model in MODELS:
        cells = []
        for m in METRICS:
            table = means[m].unstack('model').loc[list(LOGS), MODELS]
            avg = table.mean()
            rank = str(Decimal(str(ranks.loc[model, m])).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
            val = f'{avg[model]:.2f}'
            if avg[model] == avg.max():
                val = f'\\textbf{{{val}}}'
            if ranks.loc[model, m] == ranks[m].min():
                rank = f'\\textbf{{{rank}}}'
            if model == 'POPS':
                wl = '--'
            else:
                d = table['POPS'] - table[model]
                assert (d != 0).all(), f'{model} {m}: tie with POPS, W/L does not add up to the logs'
                wl = f'{(d > 0).sum()}/{(d < 0).sum()}' + ('$^\\dagger$' if pvals[m].get(model, 1) < ALPHA else '')
            cells += [val, rank, wl]
        lines.append(f'{"Automaton" if model == "PDFA-bucket" else model} & ' + ' & '.join(cells) + r' \\')
    lines.append(r'\midrule')
    lines.append(r'Seq.\ oracle & ' + ' & '.join(f'{oracle.loc[list(LOGS), m].mean():.2f} & -- & --'
                                                 for m in METRICS) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def write_main_table(data):
    means, stds, runs = seed_means(data)
    oracle = load_oracle()
    ranks = average_ranks(means)

    rows = []
    for log in LOGS:
        rows.append({'log': log, 'model': ORACLE, 'runs': 1, **{f'{m}_mean': oracle.loc[log, m] for m in METRICS}})
        for model in MODELS:
            if (log, model) not in means.index:
                continue
            rows.append({'log': log, 'model': model, 'runs': int(runs[(log, model)]),
                         **{f'{m}_mean': means.loc[(log, model), m] for m in METRICS},
                         **{f'{m}_std': stds.loc[(log, model), m] for m in METRICS}})
    for model in MODELS:
        rows.append({'log': 'avg_rank', 'model': model, **{f'{m}_mean': ranks.loc[model, m] for m in METRICS}})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, 'main_table.csv'), index=False)
    with open(os.path.join(OUT_DIR, 'main_table.tex'), 'w', encoding='utf-8') as f:
        f.write(main_table_latex(means, stds, oracle, ranks))
    with open(os.path.join(OUT_DIR, 'main_table_compact.tex'), 'w', encoding='utf-8') as f:
        f.write(compact_main_table_latex(means, oracle, ranks))

    print('\nMain table (BOS/GES/DLS, seed means):')
    show = means.round(3).astype(str)
    show = (show['bos'] + '/' + show['ges'] + '/' + show['dls']).unstack('model').reindex(index=list(LOGS),
                                                                                           columns=MODELS)
    print(show.to_string())
    print('\nAverage ranks:')
    print(ranks.round(3).to_string())
    return means, ranks


# ── Ablation table ──────────────────────────────────────────────────────────

def write_ablation_table():
    """Single-column paper table, columns as the compact main table: POPS vs its two ablations."""
    import scikit_posthocs as sp
    cols = {'bos': 'bo_combined', 'ges': 'ges_exact'}
    parts = []
    for model, sub in ABLATION_SUBS.items():
        for run in RUNS:
            path = os.path.join(sub, f'run_{run}', POPS_CSV)
            if os.path.isfile(path):
                parts.append(pd.read_csv(path).assign(model=model, run=run))
    data = pd.concat(parts, ignore_index=True)
    data = data[data['log'].isin(LOGS)]
    runs = data.groupby(['log', 'model']).size()
    for key, n in runs[runs < len(RUNS)].items():
        print(f'  [MISSING] {key}: {n} of {len(RUNS)} runs')

    names = list(ABLATION_SUBS)
    cells = {model: [] for model in names}
    for col in cols.values():
        table = data.pivot_table(index='log', columns='model', values=col).loc[list(LOGS), names]
        assert table.notna().all().all(), f'{col}: missing values'
        avg, ranks = table.mean(), table.rank(axis=1, ascending=False).mean()
        p_friedman = friedmanchisquare(*table.to_numpy().T).pvalue
        pvals = sp.posthoc_nemenyi_friedman(table.to_numpy()).to_numpy()[0]
        print(f'  {col}: Friedman p={p_friedman:.4f}, Nemenyi vs POPS {dict(zip(names[1:], pvals[1:].round(4)))}')
        for i, model in enumerate(names):
            val = f'{avg[model]:.2f}'
            rank = str(Decimal(str(ranks[model])).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
            if avg[model] == avg.max():
                val = f'\\textbf{{{val}}}'
            if ranks[model] == ranks.min():
                rank = f'\\textbf{{{rank}}}'
            wl = '--'
            if model != 'POPS':
                d = table['POPS'] - table[model]
                assert (d != 0).all(), f'{model} {col}: tie with POPS, W/L does not add up to the logs'
                sig = p_friedman < ALPHA and pvals[i] < ALPHA
                wl = f'{(d > 0).sum()}/{(d < 0).sum()}' + ('$^\\dagger$' if sig else '')
            cells[model] += [val, rank, wl]

    lines = [
        r'\begin{table}[t]',
        r'\caption{Ablation study of POPS with a set-sequence (Set-seq) encoder or a whole-bucket '
        r'decoder. Notation as in \autoref{tab:overallresults_compact}.}',
        r'\label{tab:ablation_compact}',
        r'\centering',
        r'\small',
        r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{lcclccl}',
        r'\toprule',
        r' & \multicolumn{3}{c}{BOS} & \multicolumn{3}{c}{GES} \\',
        r'\cmidrule(lr){2-4} \cmidrule(lr){5-7}',
        r'Variant & Mean & Rank & W/L & Mean & Rank & W/L \\',
        r'\midrule',
    ]
    lines += [f'{model} & ' + ' & '.join(cells[model]) + r' \\' for model in names]
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    with open(os.path.join(OUT_DIR, 'ablation_compact.tex'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


# ── Cost table (parameters, training and inference time) ────────────────────

def load_costs():
    """Rows (log, model, run): trainable parameters (automaton: transitions), training time (s),
    inference time (s) on the test set, as stored by each training script."""
    rows = []
    for log in LOGS:
        for model in MODELS:
            for run in RUNS:
                if model == 'POPS':
                    path = os.path.join(POPS_SUB, f'run_{run}', POPS_CSV)
                    if not os.path.isfile(path):
                        continue
                    r = pd.read_csv(path).set_index('log')
                    if log not in r.index:
                        continue
                    r = r.loc[log]
                    rows.append({'log': log, 'model': model, 'run': run, 'params': r['num_trainable_params'],
                                 'train_s': r['training_time_seconds'], 'infer_s': r['inference_time_seconds']})
                    continue
                base = TTNE_BASELINES.get(model) or NATIVE_BASELINES[model]
                d = os.path.join(BASELINES_ROOT, log, f'{base}_run{run}', 'TEST_SET_RESULTS')
                if not os.path.isfile(os.path.join(d, 'averaged_results.pkl')):
                    continue
                avg = _pickle(os.path.join(d, 'averaged_results.pkl'))
                params = avg.get('num_trainable_params')
                if params is None:  # automaton: one probability per transition
                    params = _pickle(os.path.join(d, 'automaton_stats.pkl'))['n_transitions']
                rows.append({'log': log, 'model': model, 'run': run, 'params': params,
                             'train_s': avg['training_time'], 'infer_s': avg['inference_time']})
    return pd.DataFrame(rows)


def write_cost_table(costs, data):
    n_test = data[data['run'] == data['run'].min()].groupby(['log', 'model']).size().groupby('log').first()
    costs = costs.assign(infer_ms=lambda d: 1000 * d['infer_s'] / d['log'].map(n_test))
    per_log = costs.groupby(['log', 'model'])[['params', 'train_s', 'infer_ms']].mean()
    per_log.to_csv(os.path.join(OUT_DIR, 'cost_table.csv'))
    per_model = per_log.groupby('model').mean().reindex(MODELS)

    def approx(n):
        return f'{n / 1e6:.1f}M' if n >= 1e6 else f'{n / 1e3:.0f}k' if n >= 1e4 else f'{n / 1e3:.1f}k'

    # Two header lines, so that the six approaches fit into one column
    names = {'ED-LSTM': ('ED-', 'LSTM'), 'SEP-LSTM': ('SEP-', 'LSTM'), 'PDFA-bucket': ('', 'Automaton'),
             'Sets2Sets': ('Sets2', 'Sets')}
    header = [names.get(m, ('', m)) for m in per_model.index]
    rows = [('Params', per_model['params'].map(approx)),
            ('Train (min)', (per_model['train_s'] / 60).map('{:.1f}'.format)),
            ('Infer. (ms)', per_model['infer_ms'].map('{:.2f}'.format))]
    lines = [
        r'\begin{table}[t]',
        r'\caption{Parameters (automaton: transition probabilities), training time, '
        r'and inference time per test sample, mean over logs and seeds.}',
        r'\label{tab:costs}',
        r'\centering',
        r'\footnotesize',
        r'\setlength{\tabcolsep}{3.5pt}',
        r'\begin{tabular}{@{}l' + 'r' * len(per_model) + '@{}}',
        r'\toprule',
        ' & ' + ' & '.join(top for top, _ in header) + r' \\',
        ' & ' + ' & '.join(bottom for _, bottom in header) + r' \\',
        r'\midrule',
    ]
    lines += [f'{label} & ' + ' & '.join(values) + r' \\' for label, values in rows]
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    with open(os.path.join(OUT_DIR, 'cost_table.tex'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\nCosts per approach (mean over logs and seeds):')
    print(per_model.round(2).to_string())


# ── Suffix-length figure ────────────────────────────────────────────────────

def write_figure(means):
    """BOS and GES by suffix length (layout of the old Figure 5), all approaches of the main table."""
    import matplotlib
    matplotlib.use('Agg')
    from visualization.pref_suf_plots_utils import _load_model_dicts_for_log, plot_all_logs

    # the count-weighted mean of every curve must equal the table value
    for log in FIGURE_LOGS:
        _, suffix_dicts, keys = _load_model_dicts_for_log(
            log, 'baselines', POPS_SUB, FIGURE_POPS_KEY, RUNS, list(FIGURE_BASELINES), 'ttne_val', None)
        assert set(keys) == {*FIGURE_BASELINES, FIGURE_POPS_KEY}, f'{log}: approaches missing in the figure: {keys}'
        for key, d in zip(keys, suffix_dicts):
            model = FIGURE_BASELINES.get(key, 'POPS')
            n = sum(v[2] for v in d.values())
            for m, idx in (('bos', 6), ('ges', 3)):
                curve_mean = sum(v[idx] * v[2] for v in d.values()) / n
                diff = abs(curve_mean - means.loc[(log, model), m])
                assert diff < TOL, f'{log} {model} {m}: curve mean differs from the table by {diff:.2e}'
    print(f'  curve means = table values for {len(FIGURE_LOGS)} logs')

    plot_all_logs(
        log_names=FIGURE_LOGS, baselines_root='baselines', approach_results_base=POPS_SUB,
        save_path=os.path.join(OUT_DIR, 'ges_bos_5_logs.pdf'), metric=['bos', 'ges'], length_axis='suffix',
        logs_per_row=1, approach_key=FIGURE_POPS_KEY, run_ids=RUNS,
        baselines_to_include=list(FIGURE_BASELINES), po_source='ttne_val', oracle_results_base=ORACLE_SUB)


def write_compact_figure(data, metric):
    """Compact figure (paper: GES): one metric by suffix length, one panel per log group. The samples of the BPIC 15 logs are
    pooled and binned by length."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    dashes = {'ED-LSTM': (0, (5, 1.5)), 'SEP-LSTM': (0, (1, 1)), 'SuTraN': (0, (3, 1, 1, 1)),
              'PDFA-bucket': (0, (1, 2.5)), 'Sets2Sets': (0, (8, 2))}
    # Okabe-Ito colors (colorblind-safe together with the dashes)
    colors = {'ED-LSTM': '#E69F00', 'SEP-LSTM': '#D55E00', 'SuTraN': '#009E73', 'PDFA-bucket': 'black',
              'Sets2Sets': '#CC79A7', 'POPS': '#0072B2'}

    idx = {'ges': 3, 'bos': 6}[metric]  # oracle: per-length [.., count (2), GES (3), .., BOS (6)]
    oracle = pd.DataFrame([
        {'log': log, 'suf_len': int(length), 'n': v[2], metric: float(v[idx])}
        for log in LOGS
        for length, v in _pickle(os.path.join(ORACLE_SUB, 'run_1', f'{log}_suffix_length_results_dict.pkl')).items()])
    ref = load_oracle()[metric]
    for log, g in oracle.groupby('log'):
        diff = abs(np.average(g[metric], weights=g['n']) - ref[log])
        assert diff < TOL, f'{log} oracle: curve mean differs from the table by {diff:.2e}'

    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Nimbus Roman', 'STIXGeneral'],
                         'mathtext.fontset': 'stix', 'font.size': 8, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, len(LOG_GROUPS), figsize=(7, 1.85), sharey=True)
    for ax, (name, logs) in zip(axes, LOG_GROUPS.items()):
        def x(lengths):  # bin centers: 0, then 1-5 -> 3, 6-10 -> 8, ...
            if len(logs) == 1:
                return lengths
            return np.where(lengths == 0, 0, (lengths - 1) // BIN_WIDTH * BIN_WIDTH + (BIN_WIDTH + 1) / 2)

        d = data[data['log'].isin(logs)]
        d = d.assign(x=x(d['suf_len'].to_numpy()))
        n = d[(d['model'] == 'POPS') & (d['run'] == d['run'].min())].groupby('x').size()
        too_few = n.index[n < MIN_SAMPLES]
        keep = n.index[n.index < too_few[0]] if len(too_few) else n.index
        print(f'  {name}: x = {keep[0]:g}..{keep[-1]:g}, {n[keep].sum() / n.sum():.1%} of the test samples shown')

        o = oracle[oracle['log'].isin(logs)]
        o = o.assign(x=x(o['suf_len'].to_numpy()), w=o[metric] * o['n']).groupby('x')[['w', 'n']].sum()
        ax.plot(keep, (o['w'] / o['n'])[keep], color='0.55', lw=1.2, label='Seq. oracle')
        curves = d.groupby(['model', 'x'])[metric].mean()
        for model in MODELS[:-1]:
            ax.plot(keep, curves[model][keep], color=colors[model], ls=dashes[model], lw=1,
                    label='Automaton' if model == 'PDFA-bucket' else model)
        ax.plot(keep, curves['POPS'][keep], color=colors['POPS'], lw=2, label='POPS')
        ax.set_title(name, fontsize=8, pad=3)
        ax.set_xlabel('Suffix length', labelpad=1)
        ax.set_ylim(0, 1.03)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
        ax.grid(axis='y', color='0.9', lw=0.5)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(length=2, pad=2)
    axes[0].set_ylabel(metric.upper())
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index('POPS'), *range(1, len(labels) - 1), 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='upper center', ncol=len(labels),
               frameon=False, handlelength=2.6, columnspacing=1.4, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0.012, 0, 1, 0.89), pad=0.3, w_pad=0.8)
    fig.savefig(os.path.join(OUT_DIR, f'{metric}_by_length.pdf'))
    plt.close(fig)


# ── Instability table ───────────────────────────────────────────────────────

def load_instability():
    """Rows (log, model, run, variant) with the instability over the reordered samples."""
    df = pd.read_csv(INSTABILITY_BASELINES)
    df = df[df['model'].isin(INSTABILITY_NAMES)].assign(model=lambda d: d['model'].map(INSTABILITY_NAMES))
    df = df[df['log'].isin(LOGS) & df['variant'].isin(VARIANTS)]
    for (log, variant), g in df.groupby(['log', 'variant']):
        shares = g.groupby('model')['perturbed_share'].first()
        if shares.max() - shares.min() > 1e-9:
            print(f'  [NOTE] {log} {variant}: reordered share differs between approaches: {shares.round(4).to_dict()}')
    return df


def write_instability(df):
    agg = (df.groupby(['log', 'model', 'variant'])
             .agg(runs=('run', 'nunique'), reordered=('perturbed_share', 'mean'),
                  changed_mean=('changed_share_perturbed_only', 'mean'),
                  changed_std=('changed_share_perturbed_only', lambda s: s.std(ddof=1)),
                  bos_between_mean=('bos_between_perturbed_only', 'mean'),
                  bos_between_std=('bos_between_perturbed_only', lambda s: s.std(ddof=1)))
             .reset_index())
    zero = [{'log': log, 'model': model, 'variant': v, 'runs': 0, 'reordered': np.nan,
             'changed_mean': 0.0, 'changed_std': np.nan, 'bos_between_mean': 1.0, 'bos_between_std': np.nan,
             'by_construction': True}
            for log in LOGS for model in ZERO_BY_CONSTRUCTION for v in VARIANTS]
    agg = pd.concat([agg.assign(by_construction=False), pd.DataFrame(zero)], ignore_index=True)
    agg.to_csv(os.path.join(OUT_DIR, 'instability.csv'), index=False)

    missing = [(log, m, v) for log in LOGS for m in TTNE_BASELINES for v in VARIANTS
               if agg[(agg['log'] == log) & (agg['model'] == m) & (agg['variant'] == v)].empty]
    if missing:
        print(f'  [MISSING] instability rows: {missing}')

    seq = list(TTNE_BASELINES)

    def get(log, model, variant, col):
        hit = agg[(agg['log'] == log) & (agg['model'] == model) & (agg['variant'] == variant)]
        return hit[col].iloc[0] if not hit.empty else np.nan

    def fmt(mean, std, pct):
        if np.isnan(mean):
            return '--'
        k = 100 if pct else 1
        d = 1 if pct else 2
        return f'{mean * k:.{d}f}' + ('' if np.isnan(std) else f'$\\pm${std * k:.{d}f}')

    for col, caption, pct, const in (
            ('changed', 'Share of changed predictions (\\%) on the test samples whose prefix was reordered, '
                        'flip / random, mean $\\pm$ std over seeds.', True, '0.0'),
            ('bos_between', 'BOS between the predictions for the normal and the reordered prefix, on the test '
                            'samples whose prefix was reordered, flip / random, mean $\\pm$ std over seeds.',
             False, '1.00')):
        lines = [
            r'\begin{table*}[t]',
            f'\\caption{{{caption}}}',
            f'\\label{{tab:instability_{col}}}',
            r'\centering',
            r'\small',
            r'\resizebox{\textwidth}{!}{%',
            r'\begin{tabular}{lccccc}',
            r'\toprule',
            r' & Reordered &  &  &  & Automaton, \\',
            r'Log & samples (\%) & ED-LSTM & SEP-LSTM & SuTraN & Sets2Sets, POPS \\',
            r'\midrule',
        ]
        for log, name in LOGS.items():
            reordered = ' / '.join(fmt(get(log, seq[0], v, 'reordered'), np.nan, True) for v in VARIANTS)
            cells = [' / '.join(fmt(get(log, m, v, f'{col}_mean'), get(log, m, v, f'{col}_std'), pct)
                                for v in VARIANTS) for m in seq]
            lines.append(f'{name} & {reordered} & ' + ' & '.join(cells) + f' & {const} / {const} \\\\')
        lines.append(r'\midrule')
        avg_cells = [' / '.join(fmt(agg[(agg['model'] == m) & (agg['variant'] == v)][f'{col}_mean'].mean(),
                                    np.nan, pct) for v in VARIANTS) for m in seq]
        lines.append('Average & & ' + ' & '.join(avg_cells) + f' & {const} / {const} \\\\')
        lines += [r'\bottomrule', r'\end{tabular}', r'}',
                  r'\par\smallskip\raggedright\footnotesize Automaton, Sets2Sets, and POPS: unaffected by '
                  r'construction, as their input has no order within a bucket.',
                  r'\end{table*}']
        with open(os.path.join(OUT_DIR, f'instability_{col}.tex'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')

    # Compact paper table: flip only, changed share / BOS between, BPIC 15 averaged over its logs
    n_seeds = agg.loc[~agg['by_construction'], 'runs'].unique()
    assert len(n_seeds) == 1, f'different numbers of seeds: {n_seeds}'

    def group_mean(logs, model, col):
        return np.mean([get(log, model, 'prefixflip', col) for log in logs])

    lines = [
        r'\begin{table}[t]',
        r'\caption{Effect of reversing the order of tied prefix events: reordered test samples and, among '
        r'these, changed predictions (\%) / BOS between original and new predictions. BPIC 15: '
        r'mean over its five logs. All other approaches are unaffected by construction.}',
        r'\label{tab:instability_compact}',
        r'\centering',
        r'\small',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{lcccc}',
        r'\toprule',
        r'Log & Reord.\ (\%) & ' + ' & '.join(seq) + r' \\',
        r'\midrule',
    ]
    for name, logs in LOG_GROUPS.items():
        cells = [f'{100 * group_mean(logs, m, "changed_mean"):.1f} / {group_mean(logs, m, "bos_between_mean"):.2f}'
                 for m in seq]
        lines.append(f'{name} & {100 * group_mean(logs, seq[0], "reordered"):.1f} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    with open(os.path.join(OUT_DIR, 'instability_compact.tex'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print('\nInstability (reordered samples only; changed share %, BOS between), seed means:')
    show = agg[~agg['by_construction']].pivot_table(index='log', columns=['variant', 'model'],
                                                    values=['changed_mean', 'bos_between_mean'])
    show['changed_mean'] *= 100
    print(show.reindex(list(LOGS)).round(2).to_string())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print('Loading per-sample results:')
    data = load_all()
    means, _ = write_main_table(data)
    print('\nAblation table:')
    write_ablation_table()
    write_cost_table(load_costs(), data)
    print('\nSuffix-length figure:')
    write_figure(means)
    for metric in PAPER_METRICS:
        write_compact_figure(data, metric)
    print('\nInstability:')
    write_instability(load_instability())
    print(f'\nWrote {OUT_DIR}/')


if __name__ == '__main__':
    main()
