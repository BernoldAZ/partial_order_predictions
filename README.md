# Partial-Order Suffix Prediction

Predictive process monitoring for event logs with **partial orders**: events in a case that share
a timestamp form a concurrent block (bucket). Our approach (**POPS**) encodes the prefix as a block graph
(GATv2 encoder) and decodes the suffix event by event with a GRU. Each step predicts the activity
and a *new-block* bit, so the predicted suffix is itself a partial order.

POPS (model version **v3**, `suffix_v3`) is compared against the suffix-prediction baselines
**SEP-LSTM, ED-LSTM, SuTraN (NDA), PDFA-bucket and Sets2Sets**, plus an Oracle-Sequential reference
point. All of them use the same splits and the same metric code.

**Contents**

- [Repository layout](#repository-layout) · [Event logs](#event-logs) · [Metrics](#metrics)
- [Pipeline overview](#pipeline-overview): every step in order, on one page
- [0. Docker](#0-docker)
- [1. Preprocessing](#1-preprocessing)
- [2. POPS](#2-pops)
- [3. Baselines](#3-baselines)
- [4. Show the results](#4-show-the-results)
- [5. Hyperparameter tuning (optional)](#5-hyperparameter-tuning-optional)
- [6. Log statistics](#6-log-statistics)

## Repository layout

```
partial_order_predictions/
├── dockerfile                 # image "ml-jupyter-gpu"  (POPS, results, statistics)
├── evaluate_suffix.ipynb      # all results of the paper: metric example, comparison, significance, instability, plots
├── Check_logs.ipynb           # statistics and splits of 24 public event logs, trace graphs
├── approach_suffix_v2/        # our approach (POPS)
│   ├── Logs/                  # raw event logs (.xes / .xes.gz)
│   ├── Generate_splits.ipynb  # preprocessing for POPS
│   ├── data_creation/         # graph / sequence dataset builders (+ Preprocessing/)
│   ├── models_v2/             # models (v3), run scripts, metrics, oracle
│   ├── run_all_suffix.py      # train + evaluate POPS on all logs, several seeds
│   ├── tune_pops.py           # hyperparameter tuning
│   ├── generate_revision_results.py   # main table, suffix-length figure, instability table
│   ├── generate_baseline_results.py   # per-log mean ± std tables, scalability
│   └── significance_tests.py          # Friedman + Nemenyi / CD diagrams
└── baselines/
    ├── dockerfile             # image "ppm-sutran-best"  (baselines)
    ├── Logs/                  # raw event logs (same files as approach_suffix_v2/Logs)
    ├── create_general_data.py # preprocessing (SuTraN pipeline)
    ├── run_all_suffix_baselines.py      # train + evaluate all baselines on all logs
    ├── eval_ttne_partial_order_val.py   # buckets from predicted TTNE (theta on validation) -> GES / BOS
    ├── create_perturbed_test_data.py    # test sets with reversed / shuffled tied prefix events
    ├── eval_instability.py              # perturbation test -> instability_summary.csv
    ├── tune_baselines.py, select_best_configs.py   # hyperparameter tuning
    ├── TRAIN_EVAL_<MODEL>.py            # one entry point per baseline
    └── SuTraN/, LSTM_seq2seq/, OneStepAheadBenchmarks/, AUTOMATA/, SETS2SETS/, ...  # model code
```

## Event logs

We use these 8 logs:

| Log name (file stem)    | Source |
|-------------------------|--------|
| `BPIC15_1` … `BPIC15_5` | BPI Challenge 2015, municipalities 1–5 |
| `BPI_Challenge_2012_A`  | BPI Challenge 2012, `A_` sub-process |
| `BPI_Challenge_2012_O`  | BPI Challenge 2012, `O_` sub-process |
| `Sepsis`                | Sepsis Cases |

Put the files (`<name>.xes` or `<name>.xes.gz`) in **both** `approach_suffix_v2/Logs/` and
`baselines/Logs/`. The two folders must contain identical files. The file stem is used as the log name everywhere.

## Metrics

All metrics compare the predicted suffix with the ground-truth suffix. **The END token is
excluded from every metric**: both suffixes are cut at their first END token.

- **GES**: graph edit similarity between the block graphs of the two suffixes. It uses the exact GED, solved as a binary program with PuLP/CBC.
- **BOS**: bucket-order similarity, i.e. the Kendall distance with penalty ½ on the shared activity occurrences (*BOS order*), multiplied by the content F1 (*BOS content*).
- **DLS**: normalised Damerau-Levenshtein similarity of the activity sequences.

The metric code is `partial_order_metrics.py`, and the same file is used in both folders.

SEP-LSTM, ED-LSTM and SuTraN predict a total order plus the time till the next event (TTNE). Their
buckets are derived from the predicted TTNE: suffix event *j* joins the bucket of event *j−1* when its
predicted TTNE is ≤ θ. θ is the *q*-quantile of the model's predicted **validation** TTNEs, where *q* is
the share of tied events in the training suffixes, so no test data is used to choose θ
([step 3c](#3c-buckets-from-the-predicted-ttne-θ-on-validation)). PDFA-bucket and Sets2Sets predict buckets directly.

---

## Pipeline overview

Each step below is explained in its own section. Run them in this order. Commands marked **P** run in
the POPS image from the repository root; commands marked **B** run in the baselines image from inside
`baselines/` (see [0. Docker](#0-docker)).

| # | Step | Image | Command |
|---|------|-------|---------|
| 1a | POPS preprocessing | P | `cd approach_suffix_v2 && python -c "from data_creation.create_graph_data import run_all_logs; run_all_logs('Logs', 'split_summary.csv')"` |
| 1b | Baselines preprocessing | B | `python3 -c "from create_general_data import run_all_logs; run_all_logs('Logs/', 'split_summary_sutran_best.csv')"` |
| 2a | Train + evaluate POPS, 5 seeds | P | `python approach_suffix_v2/run_all_suffix.py --model suffix_v3 --run-ids 1 2 3 4 5 --workers 8` |
| 2b | Oracle-Sequential | P | `python approach_suffix_v2/models_v2/run_oracle_sequential.py` |
| 3a | Train + evaluate baselines, 5 seeds | B | `python3 run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8` |
| 3b | Validation predictions | B | `python3 run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8 --eval-split val` |
| 3c | θ on validation → GES / BOS | B | `python3 eval_ttne_partial_order_val.py --workers 20 --chunksize 1` |
| 3d | Perturbed test sets | B | `python3 create_perturbed_test_data.py` |
| 3e | Evaluate on reversed prefixes | B | `python3 run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8 --test-variant prefixflip` |
| 3f | Evaluate on shuffled prefixes | B | `python3 run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8 --test-variant prefixrandom` |
| 3g | Instability | B | `python3 eval_instability.py --workers 20` |
| 4a | Main table, figure, instability table | P | `python approach_suffix_v2/generate_revision_results.py` |
| 4b | Significance tests | P | `python approach_suffix_v2/significance_tests.py revision-main --out-dir approach_suffix_v2/revision_results/significance` |
| 4c | Notebook | P | `evaluate_suffix.ipynb` |

Steps 2 and 3 are independent and can run at the same time (they write to different folders).
Steps 3b–3g need the trained models of step 3a. Step 4 needs steps 2 and 3.

All runners skip combinations whose result already exists, so an interrupted run can simply be
started again with the same command.

---

## 0. Docker

There are two images. Both expose JupyterLab on port 8887.

| Image | Built from | Used for | Mount | Working dir |
|-------|-----------|----------|-------|-------------|
| `ml-jupyter-gpu` | root `dockerfile` (PyTorch 2.4, CUDA 12.4, PyG) | POPS, results, statistics | repo root → `/workspace` | repo root |
| `ppm-sutran-best` | `baselines/dockerfile` (PyTorch 2.1, CUDA 11.8) | baselines | `baselines/` → `/app` | `baselines/` |

**Build** (once):

```bash
# from the repository root
docker build -t ml-jupyter-gpu .
cd baselines && docker build -t ppm-sutran-best . && cd ..
```

**Open a shell in a container.** All commands in this README are written as they are typed inside
such a shell.

```bash
# POPS shell: start from the repository root
docker run -it --rm --init --gpus all -v $(pwd):/workspace -w /workspace ml-jupyter-gpu bash

# Baselines shell: start from inside baselines/
cd baselines
docker run -it --rm --init --gpus all -v $(pwd):/app -w /app ppm-sutran-best bash
```

- Always pass `--init`. pm4py crashes when Python runs as process 1 in the container.
- On PowerShell, write `${PWD}` instead of `$(pwd)`.
- Without a GPU, leave out `--gpus all`. Everything runs on the CPU, but training is very slow.
- For long jobs, run the command detached instead of in a shell, e.g.
  `docker run -d --rm --init --gpus all -v $(pwd):/app -w /app ppm-sutran-best python3 run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8`.
  The runners write progress logs (`run_all_suffix_progress_run<N>.log` in `baselines/`,
  `run_all_suffix_*_progress_run<N>.log` in `approach_suffix_v2/`).

**JupyterLab** (for the notebooks):

```bash
# from the repository root -> http://localhost:8887
docker run -it --rm --init --gpus all -p 8887:8887 -v $(pwd):/workspace ml-jupyter-gpu

# from inside baselines/ -> http://localhost:8887
docker run -it --rm --init --gpus all -p 127.0.0.1:8887:8887 -v $(pwd):/app ppm-sutran-best
```

Inside JupyterLab, open a notebook and run its cells from top to bottom. Each notebook already uses
the working directory its paths expect.

---

## 1. Preprocessing

Both sides use the same SuTraN preprocessing pipeline with the same defaults:

- chronological out-of-time split, `preferred` mode
- 20 % test, and 20 % of the remaining cases for validation
- window size = 98.5th percentile of the case lengths
- standardisation with training statistics

So the train / validation / test partitions are identical.

### 1a. POPS (P)

Either open `approach_suffix_v2/Generate_splits.ipynb` and run the cell *Graph input*, or run the same
call from a POPS shell:

```bash
cd approach_suffix_v2
python -c "from data_creation.create_graph_data import run_all_logs; run_all_logs('Logs', 'split_summary.csv')"
cd ..
```

It writes `{train,val,test}_graphdataset.pt` and `tss_index.txt` to
`approach_suffix_v2/results_per_log/<log>/`, used by POPS and the oracle.

### 1b. Baselines (B)

Either run the cell *Preproses all datasets sutran* of `baselines/run_evaluate_suffix_baselines.ipynb`,
or from a baselines shell:

```bash
python3 -c "from create_general_data import run_all_logs; run_all_logs('Logs/', 'split_summary_sutran_best.csv')"
```

It writes the tensors and `tss_index.txt` to `baselines/results_per_log/<log>/`. You can also skip this
step: `run_all_suffix_baselines.py` builds the missing datasets itself before training.

**Check:** `approach_suffix_v2/split_summary.csv` and `baselines/split_summary_sutran_best.csv`
must report the same `n_train / train_pairs / n_val / val_pairs / n_test / test_pairs` per log.

---

## 2. POPS

### 2a. Train and evaluate (P)

```bash
python approach_suffix_v2/run_all_suffix.py --model suffix_v3 --run-ids 1 2 3 4 5 --workers 8
```

- Each log runs in its own subprocess. If a log runs out of GPU memory, it is retried on the CPU.
- Run *N* uses random seed *N*.
- Model selection and early stopping use the validation BOS. The hyperparameters are the tuned ones
  (written into the run scripts, see [§5](#5-hyperparameter-tuning-optional)).
- Results go to `approach_suffix_v2/results_time_gatv2_gru_nb_v3_actnb/run_N/`:
  - `results_suffix_time_gnn.csv`: one row per log (GES, BOS, DLS, …, training and inference time)
  - the trained model, the predictions `<log>_predictions.pt`, the per-sample metrics
    `<log>_per_sample_metrics.pt` and the per prefix/suffix-length dicts

| Flag | Effect |
|------|--------|
| `--model` | `suffix_v3` (POPS) |
| `--run-ids 1 2 3 4 5` | several seeds with one shared worker pool (`--run-id N` for one) |
| `--workers N` | logs trained in parallel |
| `--no-train` | load the saved model instead of training |
| `--no-eval` | only time the inference (writes `inference_times.csv`) |
| `--force` | re-evaluate even if a result exists (implies `--no-train`) |

### 2b. Oracle-Sequential (P)

A reference point. It predicts every activity correctly, but places each event in its own block.
It needs no training:

```bash
python approach_suffix_v2/models_v2/run_oracle_sequential.py
# -> approach_suffix_v2/results_oracle_sequential/run_1/results_suffix_time_gnn.csv
```

---

## 3. Baselines

All commands in a baselines shell, inside `baselines/`. The baselines that run are listed in `MODELS` at
the top of `run_all_suffix_baselines.py`: SuTraN (NDA), ED-LSTM, SEP-LSTM, PDFA-bucket and Sets2Sets.
(SuTraN (DA), CRTP-LSTM, BEST and ASTON are commented out and are not part of the results.)

### 3a. Train and evaluate

```bash
python3 run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8
```

- Writes `results_per_log/<log>/<MODEL>_results_runN/TEST_SET_RESULTS/`, with `averaged_results.pkl`
  and the decoded predictions.
- Run *N* uses seed *N*. PDFA-bucket is deterministic, so it only runs for run 1.
- The flags `--run-id`, `--workers`, `--no-train`, `--no-eval` and `--force` work as for POPS.

### 3b. Validation predictions

Loads each trained TTNE model (SuTraN, ED-LSTM, SEP-LSTM) and writes its validation predictions to
`<MODEL>_results_runN/VAL_SET_RESULTS/`. The other models are skipped.

```bash
python3 run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8 --eval-split val
```

### 3c. Buckets from the predicted TTNE (θ on validation)

```bash
python3 eval_ttne_partial_order_val.py --workers 20 --chunksize 1
```

- Computes θ from the validation predictions (step 3b), builds the buckets of the test predictions and
  scores GES and BOS.
- Writes `TEST_SET_RESULTS/po_ttne_val_results.pkl` per run and the summary `po_ttne_val_summary.csv`.
  These are the baseline GES / BOS values of the main table.

Optional θ sensitivity sweep, not used in the main table:

```bash
python3 eval_ttne_theta_sweep.py --workers 20   # θ sensitivity grid -> theta_sweep.csv (add --metrics bos,ges for GES, slow)
```

### 3d–3g. Perturbation test (reversed and shuffled tied events)

Does the prediction change when only the order of tied events in the test prefix changes? The trained
models are evaluated again on two perturbed copies of the test set: tied events reversed (`prefixflip`)
or randomly shuffled with seed 42 (`prefixrandom`). The perturbation is applied after the prefix/suffix
cut, so samples and labels are unchanged.

```bash
# 3d. build test_tensordataset_prefixflip.pt / _prefixrandom.pt per log
python3 create_perturbed_test_data.py

# 3e / 3f. evaluate the trained models -> TEST_SET_RESULTS_prefixflip/, TEST_SET_RESULTS_prefixrandom/
python3 run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8 --test-variant prefixflip
python3 run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8 --test-variant prefixrandom

# 3g. compare normal vs. perturbed predictions -> instability_summary.csv
python3 eval_instability.py --workers 20
```

- Only SuTraN, ED-LSTM and SEP-LSTM are evaluated. PDFA-bucket, Sets2Sets and POPS read a bucket as a
  set, so their instability is 0 by construction.
- `eval_instability.py` needs steps 3b, 3e and 3f. It buckets the predictions with θ from validation,
  as in step 3c.

---

## 4. Show the results

Everything here reads the result files of steps 2 and 3 and trains nothing. Missing runs, models or logs are
reported and skipped, so the scripts also work on a partial set of seeds.

The quickest way to see all results of the paper is the notebook `evaluate_suffix.ipynb` ([4c](#4c-notebook-evaluate_suffixipynb-p-jupyterlab-from-the-repository-root)).
It runs the significance tests of 4b and writes the instability tables of 4a; the main table and the
suffix-length figure of 4a (`main_table.tex`, `ges_bos_5_logs.pdf`) come only from the command in 4a.

### 4a. Main table, suffix-length figure, instability table (P)

```bash
python approach_suffix_v2/generate_revision_results.py
```

Output in `approach_suffix_v2/revision_results/`:

| File | Content |
|------|---------|
| `main_table.tex`, `main_table.csv` | BOS / GES / DLS per approach and log (mean over seeds), best per log in bold, average-rank row |
| `ges_bos_5_logs.pdf` | BOS and GES as a function of the suffix length; the gray area is the number of test samples per length |
| `instability_changed.tex`, `instability_bos_between.tex`, `instability.csv` | perturbation test: share of changed predictions, BOS between normal and perturbed predictions |

Needs: POPS (2a), oracle (2b), baselines (3a), `po_ttne_val_results.pkl` (3c) and
`instability_summary.csv` (3g).

### 4b. Significance tests (P)

```bash
python approach_suffix_v2/significance_tests.py revision-main --out-dir approach_suffix_v2/revision_results/significance
```

- POPS v3 vs. the five baselines, for GES, BOS and DLS, across the 8 logs (one score per log = mean over seeds).
- Friedman test, then a Nemenyi post-hoc test with a critical-difference diagram if the Friedman test is
  significant. With only two models a sign test is run instead.
- Output: `significance_tests.txt`, `significance_tests.csv` and `cd_<table>_<metric>.png`.
- Options: `--runs 1,2,3,4,5` (seeds to average), `--run N` (one seed), `--alpha 0.05`.

### 4c. Notebook `evaluate_suffix.ipynb` (P, JupyterLab from the repository root)

Run the cells from top to bottom.

| Section | Shows |
|---------|-------|
| *Evaluate metrics using running example* | The running example of the paper (suffix of case *b*, ⟨{b3}, {b4.1, b4.2, b4.3}⟩) with the definition and equation of every metric (DLS, CFLS, POTD, Recall, GES, BOS). The code cell, `metric_example.paper_table()`, prints the metric-comparison table of the paper (Table 1) |
| *Compare with baselines* | `generate_baseline_results.run("ttne_val")`: mean ± std per log for POPS v3, oracle and every baseline. Writes `approach_suffix_v2/baseline_results.txt` (quality) and `approach_suffix_v2/scalability_results.txt` (training / inference time, parameters). `po_source` can also be `"total"` (every baseline event its own block). The next cells run the significance tests of [4b](#4b-significance-tests-p) and show the critical-difference diagrams |
| *Instability table (perturbation test)* | Explanation of the perturbation test and two tables per log and model (flip / random): share of changed predictions and BOS between the normal and the reordered-prefix predictions. Also writes the LaTeX tables of [4a](#4a-main-table-suffix-length-figure-instability-table-p) (`instability_*.tex`, `instability.csv`) |
| *Results: per prefix-suffix len* | BOS / GES per suffix length, saved as PDF (`save_path`). Set `approach_results_base` to the POPS results folder to plot |

The instability tables only cover the seeds that were evaluated on the reordered test sets (steps 3e–3g).

### 4d. Other result files

| File | Written by |
|------|-----------|
| `baselines/po_ttne_val_summary.csv` | step 3c: baseline GES / BOS per log, model and run, with θ |
| `baselines/instability_summary.csv` | step 3g: instability per log, model, run and perturbation |
| `baselines/theta_sweep.csv` | `eval_ttne_theta_sweep.py` (optional, step 3c) |
| `approach_suffix_v2/<results folder>/run_N/results_suffix_time_gnn*.csv` | step 2: one row per log |
| `baselines/tuning/tuning_summary.csv`, `approach_suffix_v2/tuning/tuning_summary.csv` | [§5](#5-hyperparameter-tuning-optional): every configuration, per-log score and rank |

---

## 5. Hyperparameter tuning (optional)

The selected configurations are already written into the training scripts, so this section is only
needed to reproduce the selection. Protocol: one configuration per model for all logs, config 0 = the
original values plus up to 29 random configurations (sampler seed 0), training seed 0, reduced epoch
budget, selected by the mean rank of the validation BOS over the 8 logs (BEST: DLS). Only the validation
set is used.

**Baselines** (B, inside `baselines/`):

```bash
python3 tune_baselines.py --sample-configs     # once: writes tuning/configs_<MODEL>.json
python3 tune_baselines.py --models SuTraN_NDA ED_LSTM SEP_LSTM Sets2Sets PDFA_bucket --workers 10
python3 select_best_configs.py                 # -> tuning/tuning_summary.csv, tuning/best_configs.json
```

**POPS** (P, repository root). Only the graph variant (`suffix_v3`) is tuned.

```bash
python approach_suffix_v2/tune_pops.py --sample-configs
python approach_suffix_v2/tune_pops.py --workers 10
python approach_suffix_v2/tune_pops.py --select    # -> approach_suffix_v2/tuning/tuning_summary.csv, best_configs.json
```

- Finished runs are recorded in `tuning/tuning_runs.csv` and skipped on the next call. Add `--retry-failed`
  to run failed (e.g. out-of-memory) combinations again.
- After the selection, copy the values of `best_configs.json` into the constants of the `TRAIN_EVAL_<MODEL>.py`
  scripts (baselines) or the `run_suffix_v3*.py` scripts (POPS), then run steps 2 and 3.

---

## 6. Log statistics

**Repeated activities inside buckets** (P, needs step 1a):

```bash
python approach_suffix_v2/repeat_stats.py     # -> approach_suffix_v2/repeat_stats.csv
```

**Partial orders in other event logs.** `Check_logs.ipynb` (repository root, P) measures how much partial
order an event log contains, i.e. how often events in a case share a timestamp. Use it to check whether
another log is suitable for this approach:

1. Download event logs, e.g. from <https://www.processmining.org/>,
   <https://github.com/ERamaM/PredictiveMonitoringDatasets/tree/master/raw_datasets> or <https://data.4tu.nl/>.
2. Create a folder `all_event_logs/` in the repository root and save the logs there as `.xes` or
   `.xes.gz` files. The folder is git-ignored.
3. Open `Check_logs.ipynb` and run the cells.

The notebook uses the same preprocessing and chronological split as the paper and produces:

- **Statistics table** (`all_logs_table.csv`): one row per log with cases, events, activities, variants,
  average case length, share of tied cases and tied events, average size of the buckets with ≥ 2 events, and the number of
  train / validation / test cases and test samples.
- **Split figure** (`all_event_logs_splits.png`): the train / validation / test split of every log.
- **Trace graphs**: the block graph of single traces, for BPIC 15.5 and Sepsis.

We ran it on 24 logs, including the 8 logs of the paper.
