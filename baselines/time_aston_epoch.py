#!/usr/bin/env python
"""Time one ASTON training epoch per event log.

Same data, model, loss and hyperparameters as TRAIN_EVAL_ASTON.py, but only one
epoch (training + validation pass), without inference and without saving a model.
Data loading and model setup are not timed. Each log runs in its own subprocess.

Logs that run in parallel share the GPU, so their times are longer than when run
alone; use --workers 1 for undisturbed times.

Needs results_per_log/<log>/aston_data.pkl (create_aston_data.py, ml-jupyter-gpu image).
Writes aston_epoch_times.csv, one row per log (overwritten on every call).

Usage with docker (run from baselines/):
    docker run -it --rm --init -v $(pwd):/app --gpus all ppm-sutran-best python3 time_aston_epoch.py --workers 8
"""

import argparse
import csv
import json
import os
import pickle
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from run_all_suffix_baselines import EVENT_LOGS

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(_HERE, "aston_epoch_times.csv")
FIELDS = ["log", "n_train", "n_val", "device", "workers", "train_s", "val_s", "epoch_s",
          "est_150_epochs_h", "error"]
RESULT_PREFIX = "RESULT "


def time_epoch(log_name):
    """One epoch as in TRAIN_EVAL_ASTON.train_eval; returns the timings."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    import TRAIN_EVAL_ASTON as A

    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    device = A.Utils.try_gpu()

    with open(os.path.join(A.RESULTS_BASE, log_name, "aston_data.pkl"), "rb") as f:
        data = A._NumpyCompatUnpickler(f).load()
    train, val = (A._make_dataset(data[s], data["traces"], data["meta"]) for s in ("train", "val"))
    train_iter = DataLoader(train, A.BATCH_SIZE, shuffle=True)
    val_iter = DataLoader(val, A.BATCH_SIZE)

    net = A._build_model(data["meta"])
    net.apply(A._xavier_init_weights)
    net.to(device)
    loss_fn = A.SoftmaxCELoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=A.LR)

    # .item() waits for the GPU, so the wall-clock times are complete
    start = time.perf_counter()
    net.train()
    for batch in train_iter:
        optimizer.zero_grad()
        l = A._batch_loss(net, batch, loss_fn, device)
        l.sum().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()
        l.sum().item()
    train_end = time.perf_counter()
    net.eval()
    with torch.no_grad():
        for batch in val_iter:
            A._batch_loss(net, batch, loss_fn, device).sum().item()
    val_end = time.perf_counter()

    epoch_s = val_end - start
    return {"n_train": len(train), "n_val": len(val), "device": str(device),
            "train_s": round(train_end - start, 2), "val_s": round(val_end - train_end, 2),
            "epoch_s": round(epoch_s, 2),
            "est_150_epochs_h": round(epoch_s * A.NUM_EPOCHS / 3600, 2)}


def run_log(log_name, workers):
    row = {"log": log_name, "workers": workers}
    proc = subprocess.run([sys.executable, os.path.abspath(__file__), "--single", log_name],
                          cwd=_HERE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    results = [l for l in proc.stdout.splitlines() if l.startswith(RESULT_PREFIX)]
    if proc.returncode == 0 and results:
        row.update(json.loads(results[-1][len(RESULT_PREFIX):]))
    else:
        print(proc.stderr, file=sys.stderr, flush=True)
        last_line = (proc.stderr.strip().splitlines() or [""])[-1]
        row["error"] = f"exit code {proc.returncode}: {last_line}"
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time one ASTON training epoch per event log.")
    parser.add_argument("--logs", nargs="+", default=EVENT_LOGS)
    parser.add_argument("--workers", type=int, default=8, help="Logs timed in parallel (default: 8)")
    parser.add_argument("--single", help=argparse.SUPPRESS)  # internal: subprocess for one log
    args = parser.parse_args()

    if args.single:
        print(RESULT_PREFIX + json.dumps(time_epoch(args.single)), flush=True)
        sys.exit()

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_log, log, args.workers) for log in args.logs]
        for fut in as_completed(futures):
            rows.append(fut.result())
            print(rows[-1], flush=True)
            # rewritten after every log, so an interrupted run keeps the finished ones
            with open(OUT_CSV, "w", newline="") as f:
                writer = csv.DictWriter(f, FIELDS)
                writer.writeheader()
                writer.writerows(sorted(rows, key=lambda r: args.logs.index(r["log"])))
