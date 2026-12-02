"""End-to-end fine-tuning (pretrained contact model vs random init) with the same folds as every other model.
usage: 15_finetune.py DATA_DIR OUT_DIR --name ft_main --init runs/contact/main.pt|none --regime newseq --shuffles 0 [--max_folds N]"""
import argparse, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import assay, finetune
ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--name", required=True); ap.add_argument("--init", default="none")
ap.add_argument("--regime", required=True); ap.add_argument("--shuffles", default="0"); ap.add_argument("--max_folds", type=int, default=0)
ap.add_argument("--epochs", type=int, default=4)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
df = assay.load_table(a.data)
hp = dict(np.load(f"{a.data}/assay/hairpins.npz")); ids = list(hp["ids"]); hp_index = {x: i for i, x in enumerate(ids)}
dimers = dict(np.load(f"{a.data}/assay/dimers.npz"))
D = assay.hairpin_edit_matrix(list(hp["seq"]), cache=f"{a.data}/cache/hairpin_edit.npy")
sp = assay.Splitter(df, D, hp_index)
hrow = df.aptamer_id.map(hp_index).values; pidx = df.protein.map({p: i for i, p in enumerate(assay.PROTEINS)}).values
y = df.y.values.astype(np.float32)
out = f"{a.out}/{a.name}__{a.regime}.csv.gz"; res = []; t0 = time.time()
for s in [int(x) for x in a.shuffles.split(",")]:
    for k, fold in enumerate(assay.REGIMES[a.regime](sp, s)):
        if a.max_folds and k >= a.max_folds: break
        pred = finetune.fit_predict(None if a.init == "none" else a.init, hp, dimers, f"{a.data}/esm", hrow, pidx, y, fold["train"], fold["test"],
                                    epochs=a.epochs, log=lambda m: print(m, flush=True))
        h_te, h_tr = sp.h[fold["test"]], np.unique(sp.h[fold["train"]])
        res.append(pd.DataFrame(dict(row=fold["test"], shuffle=s, fold=fold["name"], group=fold["group"], mind=D[np.ix_(h_te, h_tr)].min(1), pred=pred)))
        from scipy.stats import spearmanr
        print(f"{a.name} {fold['name']} train {len(fold['train'])} test {len(fold['test'])} spearman {spearmanr(pred, y[fold['test']])[0]:.3f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        pd.concat(res).to_csv(out, index=False)
