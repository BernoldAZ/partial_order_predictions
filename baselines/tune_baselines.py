#!/usr/bin/env python
"""Hyperparameter tuning of the suffix baselines: one configuration per model,
shared by all event logs (spec/SPEC-baseline-tuning.md).

Per model, a fixed list of configurations (config 0 = the current values of the
TRAIN_EVAL script, the others sampled from the model's grid) is trained on every
log with seed TUNING_SEED and a reduced epoch budget, and scored on the
VALIDATION set only:
  - SuTraN DA/NDA, ED-LSTM, SEP-LSTM: BOS with buckets from theta calibrated on the
    validation predictions (as eval_ttne_partial_order_val.py);
  - BEST: every predicted event is its own bucket (as in its test evaluation);
  - Sets2Sets, PDFA-bucket: the buckets they predict.
DLS (with END) is recorded for every model. select_best_configs.py picks the
configuration with the best mean rank over the logs.

Each (model, config, log) runs in its own subprocess in a scratch directory
results_per_log/<log>/TUNING/<MODEL>/cfg_<NN>/, which is deleted as soon as its
scores are appended to tuning/tuning_runs.csv. That file is also the resume
state: finished combinations are skipped, so the script can be re-run after an
interruption.

FIRST TIME RUNNING: You will need the json files, and if they are not created, you need to create them first
docker run -it --rm --init -v $(pwd):/app ppm-sutran-best python3 tune_baselines.py --sample-configs

Usage (run from baselines/):
    python3 tune_baselines.py --sample-configs                  # once: writes tuning/configs_<MODEL>.json
    python3 tune_baselines.py --workers 8                       # all models
    python3 tune_baselines.py --models SuTraN_NDA ED_LSTM SEP_LSTM Sets2Sets PDFA_bucket --workers 10
    python3 tune_baselines.py --models SEP_LSTM --retry-failed --workers 2
    python3 select_best_configs.py                              # afterwards

Usage with docker (run from baselines/):
    docker run -it --rm --init -v $(pwd):/app --gpus all ppm-sutran-best python3 tune_baselines.py --sample-configs
    docker run -it --rm --init -v $(pwd):/app --gpus all ppm-sutran-best python3 tune_baselines.py --models SuTraN_NDA ED_LSTM SEP_LSTM Sets2Sets PDFA_bucket --workers 10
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

import numpy as np
import torch

from run_all_suffix_baselines import EVENT_LOGS, _MODULE_MAP, _NDA_MODELS, _read_tss_index, data_exists

# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

TUNING_SEED = 0      # training seed of every tuning run (the final runs use 1-5)
SAMPLER_SEED = 0     # seed for drawing the configurations
N_CONFIGS = 30       # per model, config 0 included (smaller grids are run completely)
TUNING_EPOCHS = 50   # SuTraN, ED-LSTM, SEP-LSTM (final: 200 / 200 / 500); Sets2Sets keeps its 20
EPOCH_MODELS = {"SuTraN_DA", "SuTraN_NDA", "ED_LSTM", "SEP_LSTM"}
TTNE_MODELS = EPOCH_MODELS  # bucketed with theta on their predicted times

_SUTRAN_SPACE = {
    "d_model": [16, 32, 64, 128],
    "num_layers": [2, 3, 4],          # encoder layers = decoder layers
    "num_heads": [4, 8],
    "dropout": [0.1, 0.2, 0.3],
    "lr": [1e-4, 2e-4, 5e-4, 1e-3],
    "batch_size": [64, 128, 256],
}
SEARCH_SPACES = {
    "SuTraN_DA": _SUTRAN_SPACE,
    "SuTraN_NDA": _SUTRAN_SPACE,
    "ED_LSTM": {
        "d_model": [32, 64, 128, 256],
        "n_layers": [1, 2, 3, 4],
        "dropout": [0.1, 0.2, 0.3],
        "lr": [1e-4, 2e-4, 5e-4, 1e-3],
        "batch_size": [64, 128, 256],
    },
    "SEP_LSTM": {
        "d_model": [50, 100, 200],
        "num_shared_layers": [1, 2],
        "num_specialized_layers": [1, 2],
        "dropout": [0.1, 0.2, 0.3],
        "lr": [5e-4, 1e-3, 2e-3, 5e-3],
        "batch_size": [64, 128, 256],
    },
    "Sets2Sets": {
        "hidden_size": [32, 64, 128],
        "learning_rate": [1e-4, 5e-4, 1e-3, 5e-3],
        "batch_size": [32, 64, 128],
    },
    "BEST": {"max_context_length": [2, 3, 5, 7, 10, 15, 20]},
    "PDFA_bucket": {"eps": [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]},
}
# Config 0: the values the TRAIN_EVAL scripts use when hparams is None.
_SUTRAN_DEFAULT = dict(d_model=32, num_layers=4, num_heads=8, dropout=0.2, lr=2e-4, batch_size=128)
DEFAULTS = {
    "SuTraN_DA": _SUTRAN_DEFAULT,
    "SuTraN_NDA": _SUTRAN_DEFAULT,
    "ED_LSTM": dict(d_model=64, n_layers=4, dropout=0.2, lr=2e-4, batch_size=128),
    "SEP_LSTM": dict(d_model=100, num_shared_layers=1, num_specialized_layers=1, dropout=0.2, lr=2e-3,
                     batch_size=128),
    "Sets2Sets": dict(hidden_size=32, learning_rate=1e-3, batch_size=64),
    "BEST": dict(max_context_length=10),
    "PDFA_bucket": dict(eps=0.05),
}
SELECTION_METRIC = {m: ("dls" if m == "BEST" else "bos") for m in SEARCH_SPACES}

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_HERE = os.path.dirname(os.path.abspath(__file__))
TUNING_DIR = os.path.join(_HERE, "tuning")
RUNS_CSV = os.path.join(TUNING_DIR, "tuning_runs.csv")
RUNS_FIELDS = ["model", "config", "log", "status", "bos", "dls", "seconds", "finished"]
_OOM_EXIT_CODE = 42


def configs_path(model):
    return os.path.join(TUNING_DIR, f"configs_{model}.json")


def scratch_dir(model, log_name, config_id):
    return os.path.join(_HERE, "results_per_log", log_name, "TUNING", model, f"cfg_{config_id:02d}")


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------

def sample_configs(model):
    """Config 0 = DEFAULTS[model]; then N_CONFIGS - 1 grid points drawn without replacement."""
    space = SEARCH_SPACES[model]
    grid = [dict(zip(space, values)) for values in itertools.product(*space.values())]
    default = DEFAULTS[model]
    assert default in grid, f"{model}: default config not in its grid"
    rest = [g for g in grid if g != default]
    drawn = random.Random(SAMPLER_SEED).sample(rest, min(N_CONFIGS - 1, len(rest)))
    return {"model": model, "sampler_seed": SAMPLER_SEED, "grid_size": len(grid),
            "tuning_epochs": TUNING_EPOCHS if model in EPOCH_MODELS else None,
            "search_space": space,
            "configs": [{"id": i, "hparams": c} for i, c in enumerate([default] + drawn)]}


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
        raise FileNotFoundError(f"{path} missing: run tune_baselines.py --sample-configs first")
    with open(path, encoding="utf-8") as f:
        return json.load(f)["configs"]


# ---------------------------------------------------------------------------
# Validation scoring
# ---------------------------------------------------------------------------

def score_predictions(model, log_name, pred_path, split, val_path):
    """Mean BOS and DLS of the predictions in `pred_path` against the `split` labels.

    TTNE models: theta from the validation predictions in `val_path` (q = train tie
    rate), exactly as eval_ttne_partial_order_val.py. `split`/`pred_path` other than
    the validation set are only used by the smoke check against that script.
    """
    from eval_ttne_partial_order import end_positions, load_pkl, train_concurrency_rate
    from eval_ttne_partial_order_val import build_po_args, calibrate_theta, load_predictions
    from partial_order_metrics import bucket_order_similarity
    from prediction_instability import dl_similarity

    log_dir = os.path.join("results_per_log", log_name)
    end_tok = load_pkl(os.path.join(log_dir, log_name + "_cardin_dict.pkl"))["concept:name"] + 1
    act_lbl = torch.load(os.path.join(log_dir, f"{split}_tensordataset.pt"), weights_only=True)[-1]
    nb_labels = torch.load(os.path.join(log_dir, f"{split}_new_block_labels.pt"), weights_only=True)
    acts = torch.load(os.path.join(pred_path, "suffix_acts_decoded.pt"), weights_only=True)
    assert acts.shape[0] == act_lbl.shape[0], (pred_path, acts.shape, act_lbl.shape)
    pred_lens, lbl_lens = end_positions(acts, end_tok), end_positions(act_lbl, end_tok)

    if model in TTNE_MODELS:
        means = load_pkl(os.path.join(log_dir, log_name + "_train_means_dict.pkl"))
        stds = load_pkl(os.path.join(log_dir, log_name + "_train_std_dict.pkl"))
        mean_std_ttne = [means["timeLabel_df"][0], stds["timeLabel_df"][0]]
        theta = calibrate_theta(val_path, mean_std_ttne, end_tok, train_concurrency_rate(log_dir, end_tok))
        _, sec, _ = load_predictions(pred_path, mean_std_ttne, end_tok)
        po_args, _ = build_po_args(acts, sec, pred_lens, act_lbl, lbl_lens, nb_labels, theta)
    elif model == "BEST":   # no times: every predicted event is its own bucket
        po_args, _ = build_po_args(acts, np.zeros(tuple(acts.shape)), pred_lens, act_lbl, lbl_lens,
                                   nb_labels, -np.inf)
    else:                   # Sets2Sets, PDFA-bucket predict the buckets
        nb = torch.load(os.path.join(pred_path, "suffix_nb_decoded.pt"), weights_only=True)
        po_args = [(acts[i, :pl].tolist(), (nb[i, :pl] > 0.5).tolist(),
                    act_lbl[i, :al].tolist(), (nb_labels[i, :al] > 0.5).tolist())
                   for i, (pl, al) in enumerate(zip(pred_lens, lbl_lens))]

    bos = float(np.mean([bucket_order_similarity(*a)[2] for a in po_args]))
    dls = float(np.mean([dl_similarity(p + [end_tok], t + [end_tok]) for p, _, t, _ in po_args]))
    return {"bos": bos, "dls": dls}


def score_val(model, log_name, run_dir):
    val_path = os.path.join(run_dir, "VAL_SET_RESULTS")
    return score_predictions(model, log_name, val_path, "val", val_path)


# ---------------------------------------------------------------------------
# One run (executed in a subprocess)
# ---------------------------------------------------------------------------

def run_one(model, log_name, hparams, run_dir):
    """Train `model` with `hparams` on `log_name`, predict the validation set, write score.json."""
    hp = dict(hparams)
    if model in EPOCH_MODELS:
        hp["num_epochs"] = TUNING_EPOCHS
    m = importlib.import_module(_MODULE_MAP[model])
    args = (log_name, _read_tss_index(log_name)) if model in _NDA_MODELS else (log_name,)
    try:
        m.train_eval(*args, run_id=TUNING_SEED, results_dir=run_dir, eval_split="val", hparams=hp)
    except Exception as e:
        if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
            sys.exit(_OOM_EXIT_CODE)
        raise
    assert not os.path.exists(os.path.join(run_dir, "TEST_SET_RESULTS")), "tuning run wrote test results"
    with open(os.path.join(run_dir, "score.json"), "w") as f:
        json.dump(score_val(model, log_name, run_dir), f)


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
    code = (f"import sys, os\nsys.path.insert(0, {_HERE!r})\nos.chdir({_HERE!r})\n"
            f"import tune_baselines as t\n"
            f"t.run_one({model!r}, {log_name!r}, {config['hparams']!r}, {run_dir!r})\n")
    start = time.time()
    rc = subprocess.run([sys.executable, "-c", code], cwd=_HERE).returncode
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
        print(f"No preprocessed data, skipped: {skipped}")
    jobs = [(model, cfg, log) for model in models for cfg in load_configs(model) for log in logs
            if (model, cfg["id"], log) not in done]
    print(f"{len(jobs)} runs to do ({len(done)} already in {RUNS_CSV})", flush=True)
    counter = [0]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(tune_one, *job, counter, len(jobs)) for job in jobs]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(SEARCH_SPACES), choices=list(SEARCH_SPACES))
    parser.add_argument("--workers", type=int, default=1, help="runs in parallel (default 1)")
    parser.add_argument("--sample-configs", action="store_true",
                        help="write tuning/configs_<MODEL>.json (existing files are kept) and exit")
    parser.add_argument("--retry-failed", action="store_true", help="run failed / OOM combinations again")
    args = parser.parse_args()
    if args.sample_configs:
        write_configs(args.models)
    else:
        tune(args.models, args.workers, args.retry_failed)
