import sys
import itertools

sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/OMNI/common")
from head_runner import *

BASE = {"hidden": 256, "p_in": 0.3, "p_h": 0.3, "wd": 0.05, "lr": 3e-4, "epochs": 60, "patience": 10, "loss": "huber", "wsum": False, "bs": 128}


def screen(folder, family_tag, split, items, seed=42):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    csv = folder / "screening.csv"
    done = set(pd.read_csv(csv)["tag"]) if csv.exists() else set()
    for tag, spec, cfgu in items:
        if tag in done:
            continue
        cfg = dict(BASE)
        cfg.update(cfgu)
        res = run(split, spec, cfg, seed)
        m = res["val"]
        row = {"tag": tag, "split": split, "layers": "+".join(spec["layers"]), "parts": "+".join(spec["parts"]),
               "cfg": json.dumps(cfgu), "val_spearman": m["overall"]["spearman"], "val_macro_spearman": m["macro_spearman"],
               "val_pearson": m["overall"]["pearson"], "val_r2": m["overall"]["r2"], "train_spearman": res["train"]["overall"]["spearman"],
               "best_epoch": res["best_epoch"], "secs": round(res["train_seconds"], 1)}
        pd.DataFrame([row]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
        registry.from_metrics(f"OMNI_{family_tag}_{tag}", "OMNI", "omnibinder-XL frozen+MLP", f"{family_tag} screening", split, seed, m, res["train"],
                              {"status": "Screening only", "trainable_params": res["trainable_params"], "train_seconds": round(res["train_seconds"], 1),
                               "config": f"layers={spec['layers']} parts={spec['parts']} cfg={json.dumps(cfgu)}",
                               "local_path": str(folder), "archive_status": "Not archived (screening)"})
        print(tag, round(row["val_spearman"], 4), round(row["val_macro_spearman"], 4), row["best_epoch"], row["secs"], flush=True)


if __name__ == "__main__":
    name = sys.argv[1]
    split = sys.argv[2] if len(sys.argv) > 2 else "B"
    O = "/home/ec2-user/SageMaker/finalRUN/MODEL/OMNI"
    if name == "B1":
        items = []
        for parts in (["first"], ["rna"], ["prot"], ["first", "rna"], ["first", "prot", "rna"]):
            for cn, cu in (("base", {}), ("lowreg", {"p_in": 0.1, "p_h": 0.1, "wd": 0.01}), ("hireg", {"p_in": 0.5, "p_h": 0.5, "wd": 0.1})):
                items.append((f"fin_{'-'.join(parts)}_{cn}", {"layers": ["fin"], "parts": parts}, cu))
        screen(f"{O}/frozen", "B1", split, items)
    if name == "B2":
        items = []
        for L in ["b2", "b4", "b6", "b8", "b10", "b12", "b14", "b16", "b18", "b20", "b22", "b24"]:
            for parts in (["first"], ["rna"], ["first", "prot", "rna"]):
                items.append((f"{L}_{'-'.join(parts)}", {"layers": [L], "parts": parts}, {}))
        screen(f"{O}/frozen_intermediate", "B2", split, items)
    if name == "B2w":
        allp = ["first", "prot", "rna"]
        items = []
        sets = {"early_mid": ["b4", "b6", "b8", "b10"], "mid_late": ["b10", "b12", "b14", "b16"], "spread": ["b4", "b8", "b12", "b16", "b20"]}
        for sn, ls in sets.items():
            items.append((f"wsum_{sn}", {"layers": ls, "parts": allp}, {"wsum": True}))
            items.append((f"wsum_{sn}_hireg", {"layers": ls, "parts": allp}, {"wsum": True, "p_in": 0.5, "p_h": 0.5, "wd": 0.1}))
        items.append(("concat_b4_b10", {"layers": ["b4", "b10"], "parts": allp}, {}))
        items.append(("concat_b4_b10_b14", {"layers": ["b4", "b10", "b14"], "parts": allp}, {}))
        screen(f"{O}/frozen_intermediate", "B2", split, items)
    if name == "B2r":
        allp = ["first", "prot", "rna"]
        items = []
        for L in ["b4", "b6", "b10", "b14"]:
            for cn, cu in (("lowreg", {"p_in": 0.1, "p_h": 0.1, "wd": 0.01}), ("hireg", {"p_in": 0.5, "p_h": 0.5, "wd": 0.1}), ("mse", {"loss": "mse"}), ("small", {"hidden": 64, "p_in": 0.5})):
                items.append((f"{L}_first-prot-rna_{cn}", {"layers": [L], "parts": allp}, cu))
        screen(f"{O}/frozen_intermediate", "B2", split, items)
