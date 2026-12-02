import csv
import fcntl
import json
import time
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "RESULTS"
REG = RESULTS / "experiment_registry.csv"
COLS = [
    "exp_id", "family", "arch", "hypothesis", "split", "seed", "status", "archive_status",
    "val_pearson", "val_spearman", "val_r2", "val_rmse", "val_mae", "val_macro_spearman",
    "train_spearman", "trainable_params", "train_seconds", "peak_gpu_mb",
    "config", "local_path", "s3_uri", "notes", "timestamp",
]


def _read():
    if not REG.exists():
        return []
    with open(REG) as f:
        return list(csv.DictReader(f))


def log(row):
    RESULTS.mkdir(parents=True, exist_ok=True)
    lock = RESULTS / ".registry.lock"
    with open(lock, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        rows = _read()
        row = dict(row)
        row["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        key = (row.get("exp_id"), row.get("split"), str(row.get("seed")))
        rows = [r for r in rows if (r["exp_id"], r["split"], r["seed"]) != key]
        rows.append({c: row.get(c, "") for c in COLS})
        with open(REG, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
        fcntl.flock(lk, fcntl.LOCK_UN)


def from_metrics(exp_id, family, arch, hypothesis, split, seed, m, train_m=None, extra=None):
    row = {
        "exp_id": exp_id, "family": family, "arch": arch, "hypothesis": hypothesis, "split": split,
        "seed": seed, "status": "Completed", "archive_status": "Upload pending",
        "val_pearson": round(m["overall"]["pearson"], 4), "val_spearman": round(m["overall"]["spearman"], 4),
        "val_r2": round(m["overall"]["r2"], 4), "val_rmse": round(m["overall"]["rmse"], 4),
        "val_mae": round(m["overall"]["mae"], 4), "val_macro_spearman": round(m["macro_spearman"], 4),
    }
    if train_m is not None:
        row["train_spearman"] = round(train_m["overall"]["spearman"], 4)
    if extra:
        row.update(extra)
    log(row)
