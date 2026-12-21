#!/usr/bin/env python
"""Hyperparameter tuning of POPS: one configuration per version, shared by all event
logs (spec/SPEC-pops-tuning.md; same protocol as baselines/tune_baselines.py).

Only the graph variant of each version is tuned (suffix_v2, suffix_v3); the other
variants of a version (seq, block, block_seq, setseq) reuse its selected configuration.
Per model, a fixed list of configurations (config 0 = the current constants of the run
script, the others sampled from the grid) is trained on every log with seed TUNING_SEED
for TUNING_EPOCHS epochs, and the best checkpoint (epoch rule of the run script) is
scored on the VALIDATION set only: BOS (selection metric) and DLS.

Each (model, config, log) runs in its own subprocess in a scratch directory
approach_suffix_v2/results_per_log/<log>/TUNING/<MODEL>/cfg_<NN>/, deleted as soon as
its scores are appended to tuning/tuning_runs.csv. That file is also the resume state:
finished combinations are skipped, so the script can be re-run after an interruption.
--select ranks the configurations per log (ties = average rank, failed = worst), takes
the lowest mean rank over the logs (tie-break: mean BOS) with the ranking code of
baselines/select_best_configs.py, and writes tuning/tuning_summary.csv and
tuning/best_configs.json.

Usage (from the repo root):
    python approach_suffix_v2/tune_pops.py --sample-configs        # once: tuning/configs_<MODEL>.json
    python approach_suffix_v2/tune_pops.py --workers 8              # both models
    python approach_suffix_v2/tune_pops.py --models suffix_v3 --retry-failed --workers 2
    python approach_suffix_v2/tune_pops.py --select                 # afterwards

Docker (from the repo root):
    docker run -it --rm --init -v $(pwd):/workspace ml-jupyter-gpu python approach_suffix_v2/tune_pops.py --sample-configs
    docker run -it --rm --init -v $(pwd):/workspace --gpus all ml-jupyter-gpu python approach_suffix_v2/tune_pops.py --workers 8
    docker run -it --rm --init -v $(pwd):/workspace ml-jupyter-gpu python approach_suffix_v2/tune_pops.py --select
"""

import argparse
import concurrent.futures
import csv
import importlib
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
from run_all_suffix import EVENT_LOGS, MODEL_CONFIGS  # noqa: E402

# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

MODELS = ["suffix_v2", "suffix_v3"]        # graph variant of each version
SEARCH_SPACE = {
    "d_model": [32, 64, 128],
    "n_gnn_layers": [1, 2, 3],
    "n_gru_layers": [1, 2],
    "nhead": [2, 4, 8],
    "dropout": [0.2, 0.3, 0.4],
    "lr": [5e-4, 1e-3, 2e-3],
    "batch_size": [64, 128, 256],
}
DEFAULT = dict(d_model=64, n_gnn_layers=2, n_gru_layers=1, nhead=4, dropout=0.4, lr=2e-3, batch_size=128)
N_CONFIGS = 30
SAMPLER_SEED = 0     # seed for drawing the configurations
TUNING_SEED = 0      # training seed of every tuning run (the final runs use 1-5)
TUNING_EPOCHS = 50   # final: MAX_EPOCHS = 200
SELECTION_METRIC = "bos"

TUNING_DIR = os.path.join(_HERE, "tuning")
RUNS_CSV = os.path.join(TUNING_DIR, "tuning_runs.csv")
RUNS_FIELDS = ["model", "config", "log", "status", "bos", "dls", "seconds", "finished"]
SUMMARY_CSV = os.path.join(TUNING_DIR, "tuning_summary.csv")
BEST_JSON = os.path.join(TUNING_DIR, "best_configs.json")
_OOM_EXIT_CODE = 42


def configs_path(model):
    return os.path.join(TUNING_DIR, f"configs_{model}.json")


def scratch_dir(model, log_name, config_id):
    return os.path.join(_HERE, "results_per_log", log_name, "TUNING", model, f"cfg_{config_id:02d}")


def data_exists(log_name):
    d = os.path.join(_HERE, "results_per_log", log_name)
    return all(os.path.isfile(os.path.join(d, f)) for f in
               ("train_graphdataset.pt", "val_graphdataset.pt", "tss_index.txt"))


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------

def sample_configs(model):
    """Config 0 = DEFAULT; then N_CONFIGS - 1 grid points drawn without replacement."""
    grid = [dict(zip(SEARCH_SPACE, values)) for values in itertools.product(*SEARCH_SPACE.values())]
    assert DEFAULT in grid, "default config not in the grid"
    rest = [g for g in grid if g != DEFAULT]
    drawn = random.Random(SAMPLER_SEED).sample(rest, N_CONFIGS - 1)
    return {"model": model, "sampler_seed": SAMPLER_SEED, "grid_size": len(grid),
            "tuning_epochs": TUNING_EPOCHS, "search_space": SEARCH_SPACE,
            "configs": [{"id": i, "hparams": c} for i, c in enumerate([DEFAULT] + drawn)]}


def write_configs(models):
    os.makedirs(TUNING_DIR, exist_ok=True)
    for model in models:
        path = configs_path(model)
        if os.path.exists(path):
            print(f"{path} exists, not overwritten (delete it to draw again)")
            continue
        with open(path, "w", encoding="utf-8") as f:
            json.dump(sample_configs(model), f, indent=1)
        print(f"wrote {path}")


def load_configs(model):
    path = configs_path(model)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} missing: run tune_pops.py --sample-configs first")
    with open(path, encoding="utf-8") as f:
        return json.load(f)["configs"]


# ---------------------------------------------------------------------------
# One run (executed in a subprocess, cwd = repo root)
# ---------------------------------------------------------------------------

def run_one(model, log_name, hparams, run_dir):
    """Train `model` with `hparams` on `log_name`, score the validation set, write score.json."""
    import torch
    m = importlib.import_module(MODEL_CONFIGS[model]["module"])
    try:
        scores = m.run(log_name, run_dir, run_id=TUNING_SEED, eval_split="val",
                       hparams={**hparams, "max_epochs": TUNING_EPOCHS})
    except Exception as e:
        if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
            sys.exit(_OOM_EXIT_CODE)
        raise
    assert not os.path.exists(os.path.join(run_dir, MODEL_CONFIGS[model]["csv_file"])), "tuning run wrote test results"
    with open(os.path.join(run_dir, "score.json"), "w") as f:
        json.dump({"bos": float(scores["bos"]), "dls": float(scores["dls"])}, f)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

_lock = threading.Lock()


def _ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def finished_runs(retry_failed):
    """(model, config, log) of the rows in tuning_runs.csv (failed rows excluded with retry_failed)."""
    if not os.path.isfile(RUNS_CSV):
        return set()
    with open(RUNS_CSV, newline="") as f:
        return {(r["model"], int(r["config"]), r["log"]) for r in csv.DictReader(f)
                if not (retry_failed and r["status"] != "ok")}


def append_row(row):
    with _lock:
        new = not os.path.isfile(RUNS_CSV)
        with open(RUNS_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RUNS_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)


def _remove_scratch(run_dir):
    shutil.rmtree(run_dir, ignore_errors=True)
    for parent in (os.path.dirname(run_dir), os.path.dirname(os.path.dirname(run_dir))):
        try:
            os.rmdir(parent)   # TUNING/<MODEL>/ and TUNING/ once empty
        except OSError:
            break


def tune_one(model, config, log_name, counter, total):
    run_dir = scratch_dir(model, log_name, config["id"])
    shutil.rmtree(run_dir, ignore_errors=True)   # leftover of an interrupted run
    tag = f"{model} | cfg {config['id']:02d} | {log_name}"
    print(f"[{_ts()}] START {tag} | {config['hparams']}", flush=True)
    code = (f"import sys, os\n"
            f"for p in ({_PROJECT_ROOT!r}, {_HERE!r}, {os.path.join(_HERE, 'models_v2')!r}):\n"
            f"    sys.path.insert(0, p)\n"
            f"os.chdir({_PROJECT_ROOT!r})\n"
            f"import tune_pops as t\n"
            f"t.run_one({model!r}, {log_name!r}, {config['hparams']!r}, {run_dir!r})\n")
    start = time.time()
    rc = subprocess.run([sys.executable, "-c", code], cwd=_PROJECT_ROOT).returncode
    score_file = os.path.join(run_dir, "score.json")
    if rc == 0 and os.path.isfile(score_file):
        with open(score_file) as f:
            scores = json.load(f)
        status = "ok"
    else:
        scores, status = {"bos": "", "dls": ""}, ("oom" if rc == _OOM_EXIT_CODE else f"failed (exit {rc})")
    append_row({"model": model, "config": config["id"], "log": log_name, "status": status,
                "seconds": round(time.time() - start, 1), "finished": _ts(), **scores})
    _remove_scratch(run_dir)
    with _lock:
        counter[0] += 1
        print(f"[{_ts()}] DONE {counter[0]}/{total} {tag} | {status} | "
              f"BOS {scores['bos']} DLS {scores['dls']}", flush=True)


def tune(models, workers, retry_failed):
    os.makedirs(TUNING_DIR, exist_ok=True)
    done = finished_runs(retry_failed)
    logs = [log for log in EVENT_LOGS if data_exists(log)]
    skipped = [log for log in EVENT_LOGS if log not in logs]
    if skipped:
        print(f"No graph datasets, skipped: {skipped}")
    jobs = [(model, cfg, log) for model in models for cfg in load_configs(model) for log in logs
            if (model, cfg["id"], log) not in done]
    print(f"{len(jobs)} runs to do ({len(done)} already in {RUNS_CSV})", flush=True)
    counter = [0]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(tune_one, *job, counter, len(jobs)) for job in jobs]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()


# ---------------------------------------------------------------------------
# Selection (ranking rule of baselines/select_best_configs.py)
# ---------------------------------------------------------------------------

def select(models):
    import pandas as pd
    sys.path.insert(0, os.path.join(_PROJECT_ROOT, "baselines"))
    from select_best_configs import rank_model   # same ranking code as the baselines

    runs = pd.read_csv(RUNS_CSV)
    runs = runs.drop_duplicates(["model", "config", "log"], keep="last")   # a retried run replaces the failed one
    runs["config"] = runs["config"].astype(int)
    for col in ("bos", "dls"):
        runs[col] = pd.to_numeric(runs[col], errors="coerce")
    summaries, best = [], {}
    for model in models:
        if not os.path.isfile(configs_path(model)) or model not in set(runs["model"]):
            print(f"{model}: no configurations or no runs, skipped")
            continue
        table = rank_model(runs[runs["model"] == model], load_configs(model), SELECTION_METRIC)
        missing = int(table["n_failed_or_missing"].sum())
        if missing:
            print(f"WARNING {model}: {missing} (config, log) runs failed or missing (ranked last)")
        top = table.iloc[0]
        best[model] = {"config": int(table.index[0]), "hparams": json.loads(top["hparams"]),
                       "metric": SELECTION_METRIC, "mean_rank": float(top["mean_rank"]),
                       "mean_bos": float(top["mean_bos"]), "n_logs": int(top["n_logs"])}
        print(f"{model}: config {best[model]['config']} {best[model]['hparams']} | mean rank "
              f"{top['mean_rank']:.2f} | mean BOS {top['mean_bos']:.4f} | {int(top['n_logs'])} logs")
        summaries.append(table.reset_index().assign(model=model, metric=SELECTION_METRIC))
    cols = ["model", "metric", "config", "hparams", "mean_rank", "mean_bos", "mean_dls", "n_failed_or_missing", "n_logs"]
    summary = pd.concat(summaries, ignore_index=True)
    summary = summary[cols + [c for c in summary.columns if c not in cols]]
    summary.to_csv(SUMMARY_CSV, index=False)
    with open(BEST_JSON, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=1)
    print(f"wrote {SUMMARY_CSV} and {BEST_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--workers", type=int, default=1, help="runs in parallel (default 1)")
    parser.add_argument("--sample-configs", action="store_true",
                        help="write tuning/configs_<MODEL>.json (existing files are kept) and exit")
    parser.add_argument("--retry-failed", action="store_true", help="run failed / OOM combinations again")
    parser.add_argument("--select", action="store_true",
                        help="rank the configurations, write tuning_summary.csv and best_configs.json")
    args = parser.parse_args()
    if args.sample_configs:
        write_configs(args.models)
    elif args.select:
        select(args.models)
    else:
        tune(args.models, args.workers, args.retry_failed)
