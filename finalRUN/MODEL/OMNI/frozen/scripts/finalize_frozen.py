import argparse
import sys

sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/OMNI/common")
from head_runner import *
from register import register_dir
from sweep import BASE

ap = argparse.ArgumentParser()
ap.add_argument("--folder", required=True)
ap.add_argument("--exp_id", required=True)
ap.add_argument("--layers", nargs="+", required=True)
ap.add_argument("--parts", nargs="+", required=True)
ap.add_argument("--cfg", default="{}")
ap.add_argument("--splits", nargs="+", default=["B"])
ap.add_argument("--seeds", type=int, nargs="+", default=[42])
ap.add_argument("--hyp", default="")
a = ap.parse_args()
torch.set_num_threads(1)
cfg = dict(BASE)
cfg.update(json.loads(a.cfg))
spec = {"layers": a.layers, "parts": a.parts}
arrs = load_feats(a.layers, a.parts)
for split in a.splits:
    for seed in a.seeds:
        out = Path(a.folder) / "results" / f"{split}_seed{seed}"
        res = run(split, spec, cfg, seed, out, arrs)
        m = res["val"]
        print(a.exp_id, split, seed, round(m["overall"]["spearman"], 4), round(m["macro_spearman"], 4), flush=True)
        r = register_dir(out, a.exp_id, "omnibinder-XL frozen + MLP head", a.hyp, split, seed,
                         f"layers={a.layers} parts={a.parts} cfg={json.dumps(cfg)}")
        print("archive", r["ok"], r["uri"], flush=True)
