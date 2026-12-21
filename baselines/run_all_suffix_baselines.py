#!/usr/bin/env python
"""Run all suffix baselines (SuTraN, CRTP-LSTM, ED-LSTM, SEP-LSTM, BEST, ASTON,
PDFA-bucket, Sets2Sets) on all event logs.

Each combination runs in a fresh subprocess so the GPU is fully released
between runs (process exit guarantees CUDA context cleanup).

Results from run N are stored in <model>_results_runN/ so all repetitions
are kept on disk — intended for later mean/std computation across 5 runs.

Skips combinations where the run-N result already exists on disk (with
--no-eval it instead looks for the inference_time.pkl marker).
Safe to re-run after an interruption.

ASTON additionally needs results_per_log/<log>/aston_data.pkl, built by
create_aston_data.py (run it first, in the ml-jupyter-gpu image); logs without
it are skipped for ASTON.

Usage:
    python run_all_suffix_baselines.py                          # run 1, 1 worker (default)
    python run_all_suffix_baselines.py --workers 12             # run 1, 12 combinations in parallel
    python run_all_suffix_baselines.py --run-id 2               # run 2
    python run_all_suffix_baselines.py --run-id 2 --workers 4 --progress-file /path/to/custom.log

Multiple repetitions with one shared worker pool (exactly --workers
subprocesses stay busy across the whole set, no draining between run ids):
    python run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8

Train / eval control (mirrors approach_suffix_v2/run_all_suffix.py):
    python run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8 --no-eval
        # train (or reuse) each model, then only run inference and write
        # <model>_results_runN/TEST_SET_RESULTS/inference_time.pkl
    python run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8 --no-train
        # skip training, load the saved trained_model.pt / best_model.pkl,
        # then evaluate (fails if no saved model exists for that run id)
    python run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8 --eval-split val
        # load the saved model and only write validation-set predictions to
        # <model>_results_runN/VAL_SET_RESULTS/ (implies --no-train); used by
        # eval_ttne_partial_order_val.py to calibrate the bucketing threshold
    python run_all_suffix_baselines.py --run-ids 1 2 3 4 5 --workers 8 --test-variant prefixflip
        # load the saved model and evaluate it on the perturbed test set from
        # create_perturbed_test_data.py, writing <model>_results_runN/
        # TEST_SET_RESULTS_prefixflip/ (implies --no-train); see eval_instability.py

Usage with docker (run from baselines/):
    docker run -it --rm -v $(pwd):/app --gpus all ppm-sutran-best python3 run_all_suffix_baselines.py --workers 8 --run-id 2
    docker run -it --rm -v $(pwd):/app --gpus all ppm-sutran-best python3 run_all_suffix_baselines.py --workers 8 --run-ids 1 2 3 4 5

Arguments
-----
   --run-id N            repetition index (1-5)
   --run-ids N [N ...]   run several repetitions with one shared worker pool
   --workers N           model x log combinations trained in parallel
   --progress-file PATH  override the progress log path
   --no-train            skip training, load the saved model
   --no-eval             skip evaluation, only time inference
   --force               re-evaluate even if the result exists (implies --no-train)
   --eval-split {test,val}  set the final inference runs on (default test; val implies --no-train)
   --test-variant {prefixflip,prefixrandom}  evaluate on a perturbed test set (implies --no-train)
"""

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
import threading
import traceback
from datetime import datetime

# ---------------------------------------------------------------------------
# Models and logs
# ---------------------------------------------------------------------------

MODELS = [
    #"SuTraN_DA",
    #"SuTraN_NDA",
    #"CRTP_LSTM_DA",
    #"CRTP_LSTM_NDA",
    #"ED_LSTM",
    #"SEP_LSTM",
    #"BEST",
    "PDFA_bucket",
    #"Sets2Sets",
    #"ASTON",
]

# Models that require a tss_index parameter (non-data-aware variants).
_NDA_MODELS = {"SuTraN_NDA", "CRTP_LSTM_NDA", "ED_LSTM", "SEP_LSTM"}
# Models whose train_eval accepts eval_split / test_variant
_SPLIT_MODELS = {"SuTraN_NDA", "ED_LSTM", "SEP_LSTM"}

EVENT_LOGS = [
    "BPIC15_1",
    "BPIC15_2",
    "BPIC15_3",
    "BPIC15_4",
    "BPIC15_5",
    "Sepsis",
    "BPI_Challenge_2012_A",
    "BPI_Challenge_2012_O",
]

# Maps model name → the directory name train_eval writes results into.
_RESULT_DIRS = {
    "SuTraN_DA":     "SUTRAN_DA_results",
    "SuTraN_NDA":    "SUTRAN_NDA_results",
    "CRTP_LSTM_DA":  "CRTP_LSTM_DA_results",
    "CRTP_LSTM_NDA": "CRTP_LSTM_NDA_results",
    "ED_LSTM":       "ED_LSTM_results",
    "SEP_LSTM":      "SEP_LSTM_results",
    "BEST":          "BEST_results",
    "ASTON":         "ASTON_results",
    "PDFA_bucket":   "PDFA_BUCKET_results",
    "Sets2Sets":     "SETS2SETS_results",
}

# Maps model name → the TRAIN_EVAL_*.py module to import.
_MODULE_MAP = {
    "SuTraN_DA":     "TRAIN_EVAL_SUTRAN_DA",
    "SuTraN_NDA":    "TRAIN_EVAL_SUTRAN_NDA",
    "CRTP_LSTM_DA":  "TRAIN_EVAL_CRTP_LSTM_DA",
    "CRTP_LSTM_NDA": "TRAIN_EVAL_CRTP_LSTM_ND",
    "ED_LSTM":       "TRAIN_EVAL_ED_LSTM",
    "SEP_LSTM":      "TRAIN_EVAL_SEP_LSTM",
    "BEST":          "TRAIN_EVAL_BEST",
    "ASTON":         "TRAIN_EVAL_ASTON",
    "PDFA_bucket":   "TRAIN_EVAL_PDFA",
    "Sets2Sets":     "TRAIN_EVAL_SETS2SETS",
}

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_HERE = os.path.dirname(os.path.abspath(__file__))
_RESULTS_BASE = os.path.join(_HERE, "results_per_log")


def _run_result_dir(model, log_name, run_id):
    return os.path.join(_RESULTS_BASE, log_name, f"{_RESULT_DIRS[model]}_run{run_id}")


def result_exists(model, log_name, run_id, do_eval=True, eval_split="test", test_variant=None):
    if test_variant is not None:
        path = os.path.join(_run_result_dir(model, log_name, run_id),
                            f"TEST_SET_RESULTS_{test_variant}", "averaged_results.pkl")
        return os.path.isfile(path)
    if eval_split == "val":
        path = os.path.join(_run_result_dir(model, log_name, run_id),
                            "VAL_SET_RESULTS", "suffix_acts_decoded.pt")
        return os.path.isfile(path)
    marker = "averaged_results.pkl" if do_eval else "inference_time.pkl"
    path = os.path.join(_run_result_dir(model, log_name, run_id),
                        "TEST_SET_RESULTS", marker)
    return os.path.isfile(path)


def data_exists(log_name):
    return os.path.isfile(os.path.join(_RESULTS_BASE, log_name, "train_tensordataset.pt"))


def aston_data_exists(log_name):
    return os.path.isfile(os.path.join(_RESULTS_BASE, log_name, "aston_data.pkl"))


def _read_tss_index(log_name):
    path = os.path.join(_RESULTS_BASE, log_name, "tss_index.txt")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return int(f.read().strip())


def _progress_file_for_run(run_id):
    return os.path.join(_HERE, f"run_all_suffix_progress_run{run_id}.log")


def _find_log_file(log_name):
    """Return the path to the log file, trying .xes.gz then .xes. None if missing."""
    for ext in (".xes.gz", ".xes"):
        path = os.path.join(_HERE, "Logs", f"{log_name}{ext}")
        if os.path.isfile(path):
            return path
    return None


# ---------------------------------------------------------------------------
# Progress logging
# ---------------------------------------------------------------------------

_log_lock = threading.Lock()


def _ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_progress(progress_file, status, model, log_name, detail=None):
    header = f"[{_ts()}] {status} | model={model} | log={log_name}"
    with _log_lock:
        print(header, flush=True)
        with open(progress_file, "a", encoding="utf-8") as f:
            f.write(header + "\n")
            if detail:
                for line in detail.splitlines():
                    f.write(f"    {line}\n")
        if detail:
            print(detail, flush=True)


# ---------------------------------------------------------------------------
# Subprocess code builders
#
# All subprocesses chdir to _HERE so that relative paths inside the
# TRAIN_EVAL_*.py files (e.g. "results_per_log/...") resolve correctly.
# ---------------------------------------------------------------------------

_PREAMBLE = f"""\
import sys, os
sys.path.insert(0, {_HERE!r})
os.chdir({_HERE!r})
"""

_GPU_CLEANUP = """\
try:
    import torch, gc
    torch.cuda.empty_cache()
    gc.collect()
except Exception:
    pass
"""


def _build_data_code(log_name, log_file):
    log_path = os.path.relpath(log_file, _HERE)
    return (
        _PREAMBLE
        + f"from create_general_data import construct_datasets\n"
        + f"construct_datasets(log_path={log_path!r}, log_name={log_name!r})\n"
        + _GPU_CLEANUP
    )


_OOM_EXIT_CODE = 42


class _OOMError(Exception):
    pass


def _build_model_code(model, log_name, tss_index, run_id, results_dir,
                      use_cpu=False, do_train=True, do_eval=True, eval_split="test",
                      test_variant=None):
    module = _MODULE_MAP[model]
    if model in _NDA_MODELS:
        call_args = f"log_name={log_name!r}, tss_index={tss_index}, run_id={run_id}, results_dir={results_dir!r}"
    else:
        call_args = f"log_name={log_name!r}, run_id={run_id}, results_dir={results_dir!r}"
    if not do_train:
        call_args += ", do_train=False"
    if not do_eval:
        call_args += ", do_eval=False"
    if eval_split != "test":
        call_args += f", eval_split={eval_split!r}"
    if test_variant is not None:
        call_args += f", test_variant={test_variant!r}"
    call = f"m.train_eval({call_args})"

    cpu_env = "import os; os.environ['CUDA_VISIBLE_DEVICES'] = ''\n" if use_cpu else ""

    # When running on GPU, catch OOM and exit with sentinel so the orchestrator
    # can retry the same job on CPU without counting it as a hard failure.
    oom_guard = (
        f"except Exception as _e:\n"
        f"    _oom = 'out of memory' in str(_e).lower()\n"
        f"    try:\n"
        f"        import torch; _oom = _oom or isinstance(_e, torch.cuda.OutOfMemoryError)\n"
        f"    except Exception: pass\n"
        f"    if _oom:\n"
        f"        import sys as _sys; _sys.exit({_OOM_EXIT_CODE})\n"
        f"    raise\n"
    ) if not use_cpu else "except Exception: raise\n"

    return (
        _PREAMBLE
        + cpu_env
        + f"import {module} as m\n"
        + f"try:\n"
        + f"    {call}\n"
        + oom_guard
        + _GPU_CLEANUP
    )


def _run_subprocess(code):
    result = subprocess.run([sys.executable, "-c", code], cwd=_HERE)
    if result.returncode == _OOM_EXIT_CODE:
        raise _OOMError()
    if result.returncode != 0:
        sig = -result.returncode if result.returncode < 0 else None
        raise RuntimeError(
            f"Subprocess exited with code {result.returncode}"
            + (f" (killed by signal {sig})" if sig else "")
        )


# ---------------------------------------------------------------------------
# Per-job runner (one model × one log)
# ---------------------------------------------------------------------------

def _train_one(model, log_name, tss, run_id, progress_file, do_train=True, do_eval=True,
               eval_split="test", test_variant=None):
    log_progress(progress_file, "RUNNING", model, log_name)
    try:
        dst = _run_result_dir(model, log_name, run_id)
        try:
            _run_subprocess(_build_model_code(model, log_name, tss, run_id, dst,
                                              use_cpu=False, do_train=do_train, do_eval=do_eval,
                                              eval_split=eval_split, test_variant=test_variant))
        except _OOMError:
            log_progress(progress_file, "OOM→CPU", model, log_name)
            _run_subprocess(_build_model_code(model, log_name, tss, run_id, dst,
                                              use_cpu=True, do_train=do_train, do_eval=do_eval,
                                              eval_split=eval_split, test_variant=test_variant))

        # train_eval now writes straight into the run dir; this move only fires
        # for legacy output left in the fixed <MODEL>_results directory.
        src = os.path.join(_RESULTS_BASE, log_name, _RESULT_DIRS[model])
        if os.path.isdir(src) and not os.path.isdir(dst):
            shutil.move(src, dst)

        log_progress(progress_file, "DONE", model, log_name)
    except Exception:
        log_progress(progress_file, "ERROR", model, log_name,
                     detail=traceback.format_exc())


def _run_combination(model, log_name, run_id, progress_file, do_train=True, do_eval=True,
                     force=False, eval_split="test", test_variant=None):
    """Run one model × log combination. Called from thread pool."""
    if not data_exists(log_name):
        print(f"[SKIP-NO-DATA] model={model} | log={log_name}", flush=True)
        return
    if model == "ASTON" and not aston_data_exists(log_name):
        print(f"[SKIP-NO-DATA] model={model} | log={log_name} — run create_aston_data.py first",
              flush=True)
        return
    if model == "PDFA_bucket" and run_id != 1:
        print(f"[SKIP-DETERMINISTIC] model={model} | log={log_name} | run={run_id}", flush=True)
        return
    if (eval_split != "test" or test_variant is not None) and model not in _SPLIT_MODELS:
        print(f"[SKIP-UNSUPPORTED] model={model} | log={log_name}", flush=True)
        return
    if not force and result_exists(model, log_name, run_id, do_eval, eval_split, test_variant):
        print(f"[SKIP] model={model} | log={log_name}", flush=True)
        return
    if force or eval_split == "val" or test_variant is not None:
        do_train = False
    tss = None
    if model in _NDA_MODELS:
        tss = _read_tss_index(log_name)
        if tss is None:
            print(f"[SKIP-NO-TSS] model={model} | log={log_name} "
                  f"— tss_index.txt missing, re-run preprocessing", flush=True)
            return
    _train_one(model, log_name, tss, run_id, progress_file, do_train, do_eval, eval_split,
               test_variant)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def _run_preprocessing():
    """Build the tensor datasets for every event log that does not have them
    yet. Sequential — typically already cached."""
    for log_name in EVENT_LOGS:
        if data_exists(log_name):
            print(f"[DATA-SKIP] {log_name}", flush=True)
            continue
        log_file = _find_log_file(log_name)
        if log_file is None:
            print(f"[DATA-MISSING] {log_name} — not found in Logs/ (.xes.gz or .xes)", flush=True)
            continue
        print(f"[DATA-RUNNING] {log_name}", flush=True)
        try:
            _run_subprocess(_build_data_code(log_name, log_file))
            print(f"[DATA-DONE] {log_name}", flush=True)
        except Exception:
            print(f"[DATA-ERROR] {log_name}\n{traceback.format_exc()}", flush=True)


def run_all_suffix(run_id=1, progress_file=None, workers=1, do_train=True, do_eval=True,
                   force=False, eval_split="test", test_variant=None):
    progress_file = progress_file or _progress_file_for_run(run_id)
    os.makedirs(_RESULTS_BASE, exist_ok=True)

    print(f"Run ID             : {run_id}")
    print(f"Train / Eval       : {do_train} / {do_eval}")
    print(f"Force re-eval       : {force}")
    print(f"Workers (combinations) : {workers}")
    print(f"Total combinations     : {len(EVENT_LOGS) * len(MODELS)}")
    print(f"Progress file      : {progress_file}\n", flush=True)

    # ── Step 1: preprocessing ────────────────────────────────────────────────
    _run_preprocessing()

    # ── Step 2: model training — parallelised at the combination level ────────
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_run_combination, model, log_name, run_id, progress_file,
                        do_train, do_eval, force, eval_split, test_variant): (model, log_name)
            for log_name in EVENT_LOGS
            for model in MODELS
        }
        for fut in concurrent.futures.as_completed(futures):
            model, log_name = futures[fut]
            try:
                fut.result()
            except Exception:
                print(f"[COMBO-FATAL] model={model} | log={log_name}\n{traceback.format_exc()}",
                      flush=True)


def run_all_suffix_repeats(run_ids=(1, 2, 3, 4, 5), workers=1, progress_file=None,
                           do_train=True, do_eval=True, force=False, eval_split="test",
                           test_variant=None):
    """Run the full model × log grid for every run_id in `run_ids` using a
    single shared thread pool, so exactly `workers` subprocesses stay busy
    across the whole job set (the pool is never drained between run_ids).

    Each run_id keeps its own progress log (``_progress_file_for_run``) unless
    `progress_file` is given, in which case all jobs log to that one file.
    """
    run_ids = list(run_ids)
    os.makedirs(_RESULTS_BASE, exist_ok=True)

    print(f"Run IDs            : {run_ids}")
    print(f"Train / Eval       : {do_train} / {do_eval}")
    print(f"Force re-eval       : {force}")
    print(f"Workers (global)   : {workers}")
    print(f"Total combinations : {len(run_ids) * len(EVENT_LOGS) * len(MODELS)}\n", flush=True)

    # ── Step 1: preprocessing (once) ────────────────────────────────────────
    _run_preprocessing()

    # ── Step 2: one global pool over all (run_id, log, model) jobs ──────────
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for run_id in run_ids:
            pf = progress_file or _progress_file_for_run(run_id)
            for log_name in EVENT_LOGS:
                for model in MODELS:
                    fut = pool.submit(_run_combination, model, log_name, run_id, pf,
                                      do_train, do_eval, force, eval_split, test_variant)
                    futures[fut] = (run_id, model, log_name)
        for fut in concurrent.futures.as_completed(futures):
            run_id, model, log_name = futures[fut]
            try:
                fut.result()
            except Exception:
                print(f"[COMBO-FATAL] run={run_id} | model={model} | log={log_name}\n"
                      f"{traceback.format_exc()}", flush=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run all suffix baselines on all event logs."
    )
    parser.add_argument(
        "--run-id",
        type=int,
        default=1,
        help="Which repetition to run (1-5). Results are stored in "
             "<model>_results_runN/ so all runs are kept. (default: 1)",
    )
    parser.add_argument(
        "--run-ids",
        type=int,
        nargs="+",
        default=None,
        help="Run several repetitions with ONE shared worker pool so exactly "
             "--workers subprocesses stay busy across the whole set (e.g. "
             "--run-ids 1 2 3 4 5). Overrides --run-id.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of event logs to train in parallel. Each worker runs all "
             "models for its log sequentially. Increase only if GPU memory allows. "
             "(default: 1)",
    )
    parser.add_argument(
        "--progress-file",
        default=None,
        help="Override the progress log file path (default: auto-derived from --run-id)",
    )
    parser.add_argument(
        "--no-train",
        action="store_true",
        help="Skip training; load the saved model for each model / log / run_id",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip evaluation; only run inference and record its time",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-evaluate every model / log combination even if its run-N "
             "result already exists (bypasses the result_exists skip). Implies "
             "--no-train: the saved model is loaded and only evaluation is "
             "redone, overwriting the existing TEST_SET_RESULTS.",
    )
    parser.add_argument(
        "--eval-split",
        choices=["test", "val"],
        default="test",
        help="Set the final inference runs on. 'val' loads the saved model "
             "(implies --no-train) and only writes validation-set predictions "
             "to VAL_SET_RESULTS/. (default: test)",
    )
    parser.add_argument(
        "--test-variant",
        choices=["prefixflip", "prefixrandom"],
        default=None,
        help="Evaluate the saved model (implies --no-train) on the perturbed "
             "test set test_tensordataset_<variant>.pt from "
             "create_perturbed_test_data.py; results go to "
             "TEST_SET_RESULTS_<variant>/. (default: normal test set)",
    )
    args = parser.parse_args()
    if args.run_ids:
        run_all_suffix_repeats(run_ids=args.run_ids, workers=args.workers,
                               progress_file=args.progress_file,
                               do_train=not args.no_train, do_eval=not args.no_eval,
                               force=args.force, eval_split=args.eval_split,
                               test_variant=args.test_variant)
    else:
        run_all_suffix(run_id=args.run_id, progress_file=args.progress_file,
                       workers=args.workers,
                       do_train=not args.no_train, do_eval=not args.no_eval,
                       force=args.force, eval_split=args.eval_split,
                       test_variant=args.test_variant)
