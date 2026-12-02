"""Fit every model on every fold of every regime and store out-of-fold predictions.
usage: 06_run_models.py DATA_DIR OUT_DIR --models wtdist,gbm_seq,... --regimes newseq,... [--jobs 8]
Output: OUT_DIR/<model>__<regime>.csv.gz with columns row, shuffle, fold, group, mind, pred (row = row of assay_table.csv)
"""
import argparse, os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import assay, baselines

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out")
ap.add_argument("--models", default="wtdist,gbm_seq,gbm_wt,cnn"); ap.add_argument("--regimes", default="random,newseq,newshape,lopo,lopo_strict")
ap.add_argument("--jobs", type=int, default=8)
ap.add_argument("--emb", default="", help="tag=path.npy frozen RNA-node embeddings [n,27,d] for the neural head")
ap.add_argument("--features", default="", help="tag=path.npz,tag2=path2.npz (frozen contact-model features, 08_contact_features.py)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
df = assay.load_table(a.data)
hp = np.load(f"{a.data}/assay/hairpins.npz"); ids = list(hp["ids"]); hp_index = {x: i for i, x in enumerate(ids)}
D = assay.hairpin_edit_matrix(list(hp["seq"]), cache=f"{a.data}/cache/hairpin_edit.npy")
sp = assay.Splitter(df, D, hp_index)
ctx = baselines.feature_table(df); ctx["y"] = df.y.values.astype(np.float32); ctx["onehot"] = baselines.onehot(df.aptamer_rna.values)
ctx["feat"] = {}
for kv in [x for x in a.features.split(",") if x]:
    tag, path = kv.split("=")
    path, _, key = path.partition(":")
    ctx["feat"][tag] = baselines.zscore_by_protein(np.load(path)[key or "feats"].astype(np.float32), ctx["pidx"])
import torch
ctx["emb"], ctx["emb_np"] = {}, {}
assert (df.prefix.str.len() == 1).all()   # the Katz input places the hairpin after a 1-nt prefix
ctx["katz_x"] = baselines.katz_inputs(df)
for kv in [x for x in a.emb.split(",") if x]:
    tag, path = kv.split("="); ctx["emb_np"][tag] = np.load(path, mmap_mode="r")
torch.set_num_threads(1)


def run(model, fold, shuffle):
    pred = baselines.get_model(model)(ctx, fold)
    h_te, h_tr = sp.h[fold["test"]], np.unique(sp.h[fold["train"]])
    mind = D[np.ix_(h_te, h_tr)].min(1)          # edit distance to the nearest training hairpin
    return pd.DataFrame(dict(row=fold["test"], shuffle=shuffle, fold=fold["name"], group=fold["group"], mind=mind, pred=pred))


for regime in a.regimes.split(","):
    folds = [(f, s) for s in range(assay.N_SHUFFLES[regime]) for f in assay.REGIMES[regime](sp, s)]
    print(regime, len(folds), "folds; train sizes", sorted({len(f['train']) // 1000 for f, _ in folds}), "k; test sizes", sorted({len(f['test']) // 100 for f, _ in folds}), "x100", flush=True)
    for model in a.models.split(","):
        out = f"{a.out}/{model}__{regime}.csv.gz"
        if os.path.exists(out):
            continue
        res = Parallel(n_jobs=1 if (model == "wtdist" or model.startswith("ehead_gpu")) else a.jobs)(delayed(run)(model, f, s) for f, s in folds)
        pd.concat(res).to_csv(out, index=False); print("  wrote", out, flush=True)
