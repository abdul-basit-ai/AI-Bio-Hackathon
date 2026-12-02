import argparse, time, sys, json
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common")
from head_lib import *
from exp_io import finish, BASE

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--folder", required=True)
ap.add_argument("--spec", required=True)
ap.add_argument("--split", default="B")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--h", type=int, default=1024)
ap.add_argument("--dropout", type=float, default=0.6)
ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--loss", default="huber")
ap.add_argument("--hyp", default="")
ap.add_argument("--target", default="z")
ap.add_argument("--layers_desc", default="")
a = ap.parse_args()
spec = a.spec.split(",")
df = data.load_table()
y = df["rscore"].to_numpy(float)
tr, va = data.train_val(a.split)
rbp = df["rbp"].to_numpy()
X = load_feats(spec)
t = time.time()
pv, ptr, rows, npar = train_head(X, y, tr, va, rbp[va], seed=a.seed, h=a.h, dropout=a.dropout, wd=a.wd, lr=a.lr,
                                 layers=a.layers, loss=a.loss, target=a.target, prot=rbp)
sec = time.time() - t
m = metrics.full(y[va], pv, rbp[va])
mtr = metrics.full(y[tr], ptr, rbp[tr])
cfg = {"features": spec, "head": {"hidden": a.h, "dropout": a.dropout, "weight_decay": a.wd, "lr": a.lr, "layers": a.layers, "loss": a.loss},
       "target": a.target, "split": a.split, "seed": a.seed, "target": "rscore standardized on train", "frozen": "all pretrained CORAL parameters"}
cmd = "python MODEL/CORAL/common/run_frozen.py " + " ".join(sys.argv[1:])
finish(BASE / a.folder, a.exp, "coral_frozen_mlp", a.hyp, a.split, a.seed, df, va, pv, m, mtr, rows, cfg, npar, sec, 0, cmd,
       f"features={a.spec}", a.layers_desc, "none (head only)")
print(a.exp, a.split, round(m["overall"]["spearman"], 4), round(m["macro_spearman"], 4))
