import json
from pathlib import Path
import pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "check3"
rows = []
for cfgp in sorted((ROOT / "MODEL").rglob("config.yaml")):
    rd = cfgp.parent
    if not rd.name.count("_seed"):
        continue
    try:
        cfg = yaml.safe_load(open(cfgp))
    except Exception:
        continue
    if not isinstance(cfg, dict) or "split" not in cfg:
        continue
    want = rd.name.rsplit("_seed", 1)[0]
    rows.append({"run_dir": str(rd.relative_to(ROOT)), "dir_split": want, "cfg_split": cfg["split"], "dir_seed": rd.name.rsplit("_seed", 1)[1], "cfg_seed": cfg.get("seed"),
                 "has_best_pt": (rd / "best.pt").exists(), "match": want == cfg["split"] and str(cfg.get("seed")) == rd.name.rsplit("_seed", 1)[1]})
R = pd.DataFrame(rows)
R.to_csv(OUT / "run_dir_config_consistency.csv", index=False)
print(len(R), "run dirs with config.yaml; mismatches:", int((~R.match).sum()), "; with best.pt:", int(R.has_best_pt.sum()))
src = []
for p in (ROOT / "MODEL").rglob("*.py"):
    if "__pycache__" in str(p) or "FINAL_EVALUATION" in str(p):
        continue
    t = p.read_text()
    if "torch.load(" in t:
        src.append(str(p.relative_to(ROOT)))
json.dump({"python_files_calling_torch.load": src}, open(OUT / "torch_load_callers.json", "w"), indent=1)
print(src)
