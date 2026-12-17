#!/usr/bin/env python
"""Pick one configuration per baseline from the tuning runs (spec/SPEC-baseline-tuning.md).

Reads tuning/tuning_runs.csv (written by tune_baselines.py) and tuning/configs_<MODEL>.json.
Per model and log, the configurations are ranked by the validation metric (BOS; BEST: DLS),
higher = better, ties = average rank; a failed or missing run gets the worst rank. The
selected configuration has the lowest mean rank over the logs (tie-break: higher mean metric).

Writes
    tuning/tuning_summary.csv  one row per (model, config): hparams, per-log metric and rank,
                               mean rank, mean BOS / DLS, number of failed or missing runs
    tuning/best_configs.json   model -> selected config id, hparams, mean rank, mean metric

Usage (run from baselines/):
    python3 select_best_configs.py
    docker run -it --rm --init -v $(pwd):/app ppm-sutran-best python3 select_best_configs.py
"""

import json
import os

import pandas as pd

from run_all_suffix_baselines import EVENT_LOGS
from tune_baselines import RUNS_CSV, SEARCH_SPACES, SELECTION_METRIC, TUNING_DIR, configs_path, load_configs

SUMMARY_CSV = os.path.join(TUNING_DIR, "tuning_summary.csv")
BEST_JSON = os.path.join(TUNING_DIR, "best_configs.json")


def rank_model(runs, configs, metric):
    """Summary table of one model (sorted, best first); `runs` holds only this model's rows."""
    ids = [c["id"] for c in configs]
    logs = [log for log in EVENT_LOGS if log in set(runs["log"])]
    table = pd.DataFrame({"config": ids, "hparams": [json.dumps(c["hparams"]) for c in configs]}).set_index("config")
    ok = runs[runs["status"] == "ok"]
    n_bad = pd.Series(0, index=ids)
    for log in logs:
        r = ok[ok["log"] == log].set_index("config")
        values = r[metric].reindex(ids)
        n_bad += values.isna().astype(int)
        table[f"{log} {metric}"] = values
        table[f"{log} rank"] = values.rank(ascending=False, method="average", na_option="bottom")
        for other in ("bos", "dls"):
            table[f"_{log} {other}"] = r[other].reindex(ids)
    rank_cols = [f"{log} rank" for log in logs]
    table["mean_rank"] = table[rank_cols].mean(axis=1)
    for other in ("bos", "dls"):
        table[f"mean_{other}"] = table[[f"_{log} {other}" for log in logs]].mean(axis=1)
    table = table.drop(columns=[c for c in table.columns if c.startswith("_")])
    table["n_failed_or_missing"] = n_bad
    table["n_logs"] = len(logs)
    return table.sort_values(["mean_rank", f"mean_{metric}"], ascending=[True, False])


def main():
    runs = pd.read_csv(RUNS_CSV)
    runs = runs.drop_duplicates(["model", "config", "log"], keep="last")   # a retried run replaces the failed one
    runs["config"] = runs["config"].astype(int)
    for col in ("bos", "dls"):
        runs[col] = pd.to_numeric(runs[col], errors="coerce")

    summaries, best = [], {}
    for model in SEARCH_SPACES:
        if not os.path.isfile(configs_path(model)) or model not in set(runs["model"]):
            print(f"{model}: no configurations or no runs, skipped")
            continue
        metric = SELECTION_METRIC[model]
        table = rank_model(runs[runs["model"] == model], load_configs(model), metric)
        missing = int(table["n_failed_or_missing"].sum())
        if missing:
            print(f"WARNING {model}: {missing} (config, log) runs failed or missing (ranked last)")
        top = table.iloc[0]
        best[model] = {"config": int(table.index[0]), "hparams": json.loads(top["hparams"]),
                       "metric": metric, "mean_rank": float(top["mean_rank"]),
                       f"mean_{metric}": float(top[f"mean_{metric}"]), "n_logs": int(top["n_logs"])}
        print(f"{model}: config {best[model]['config']} {best[model]['hparams']} | mean rank "
              f"{top['mean_rank']:.2f} | mean {metric} {top[f'mean_{metric}']:.4f} | {int(top['n_logs'])} logs")
        summaries.append(table.reset_index().assign(model=model, metric=metric))

    cols = ["model", "metric", "config", "hparams", "mean_rank", "mean_bos", "mean_dls", "n_failed_or_missing", "n_logs"]
    summary = pd.concat(summaries, ignore_index=True)
    summary = summary[cols + [c for c in summary.columns if c not in cols]]
    summary.to_csv(SUMMARY_CSV, index=False)
    with open(BEST_JSON, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=1)
    print(f"wrote {SUMMARY_CSV} and {BEST_JSON}")


if __name__ == "__main__":
    main()
