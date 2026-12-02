import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_bootstrap as pb

MANIFEST = HERE.parent / "RESULTS" / "final_evaluation_manifest.json"


def check_stage(stage):
    if stage == "test":
        if not MANIFEST.exists():
            raise SystemExit(f"stage test refused: {MANIFEST} does not exist")
        if json.load(open(MANIFEST)).get("locked") is not True:
            raise SystemExit("stage test refused: final_evaluation_manifest.json is not locked")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["val", "test"])
    ap.add_argument("--pred-index", required=True)
    ap.add_argument("--split", default="B")
    ap.add_argument("--group", default="cluster_id", choices=["cluster_id", "sequence_id"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--only", default=None)
    ap.add_argument("--comparisons", default=str(HERE / "comparisons.yaml"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    check_stage(a.stage)
    partition = "val" if a.stage == "val" else "test"
    index = json.load(open(a.pred_index))
    comps = yaml.safe_load(open(a.comparisons))
    if a.only:
        keep = set(a.only.split(","))
        comps = [c for c in comps if c["id"] in keep]
    tag = "val_dryrun" if a.stage == "val" else "test"
    suffix = "" if a.group == "cluster_id" else f"_{a.group}"
    if a.split != "B":
        suffix = f"_{a.split}{suffix}"
    out = Path(a.out) if a.out else HERE / "results" / f"{tag}_statistical_uncertainty{suffix}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    summaries, details, skipped = [], [], []
    for c in comps:
        if c["a"] not in index or c["b"] not in index:
            skipped.append({"id": c["id"], "reason": "model missing from prediction index"})
            continue
        t0 = time.time()
        ro = bool(c.get("rank_only", False))
        long, summ = pb.compare(index[c["a"]], index[c["b"]], a.split, partition, a.group, a.n_boot, a.boot_seed,
                                c.get("a_mode", "seeds"), ro, ro)
        for df in (long, summ):
            df.insert(0, "comparison", c["id"])
            df.insert(1, "model_A", c["a"])
            df.insert(2, "model_B", c["b"])
        summ["split"] = a.split
        summ["partition"] = partition
        summ["group_key"] = a.group
        summ["n_boot"] = a.n_boot
        summ["n_rows"] = int(long["n_rows"].iloc[0])
        summ["n_groups"] = int(long["n_groups"].iloc[0])
        summ["description"] = c.get("desc", "")
        summaries.append(summ)
        details.append(long)
        print(c["id"], f"{time.time() - t0:.1f}s", flush=True)
    if summaries:
        pd.concat(summaries).to_csv(out, index=False)
        pd.concat(details).to_csv(str(out).replace(".csv", "_detail.csv"), index=False)
    if skipped:
        json.dump(skipped, open(str(out).replace(".csv", "_skipped.json"), "w"), indent=1)
        print("skipped", skipped)
    print("wrote", out)


if __name__ == "__main__":
    main()
