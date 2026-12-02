import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core
from configs import ALL, make_cfg


def out_root(cfg):
    if cfg["group"] == "hybrid_omni_proxy":
        return core.MODEL_DIR / "OMNI" / "hybrid_gnn" / "protein_holdout_proxy" / cfg["name"]
    if cfg["group"] in ("hybrid_omni", "hybrid_coral"):
        return core.MODEL_DIR / ("OMNI" if cfg["group"] == "hybrid_omni" else "CORAL") / "hybrid_gnn" / cfg["name"]
    if cfg["family"] == "GNN_PRIOR":
        return core.MODEL_DIR / "GNN_prior" / "runs" / cfg["name"]
    base = "GNN" if cfg["family"] == "GNN" else "DEEP_LEARNING"
    return core.MODEL_DIR / base / cfg["group"] / cfg["name"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", nargs="*")
    ap.add_argument("--group", nargs="*")
    ap.add_argument("--split", nargs="+", default=["B"])
    ap.add_argument("--seed", nargs="+", type=int, default=[42])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no_archive", action="store_true")
    a = ap.parse_args()
    for cfg in ALL:
        if a.name and cfg["name"] not in a.name:
            continue
        if a.group and cfg["group"] not in a.group:
            continue
        for sp in a.split:
            for sd in a.seed:
                m = core.run(cfg, sp, sd, out_root(cfg), archive=False, force=a.force)
                if m:
                    print(cfg["group"], cfg["name"], sp, sd, round(m["overall"]["spearman"], 4), round(m["macro_spearman"], 4), flush=True)
                else:
                    print(cfg["group"], cfg["name"], sp, sd, "FAILED", flush=True)


if __name__ == "__main__":
    main()
