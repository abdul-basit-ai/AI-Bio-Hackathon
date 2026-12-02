import sys
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common")
from head_lib import *
df = data.load_table()
y = df["rscore"].to_numpy(float)
tr, va = data.train_val("B")
rbp = df["rbp"].to_numpy()
specs = {
    "s1all+prot": ["s1_rna_mean", "s1_rna_cls", "s1_rna_max", "s1_prot_mean"],
    "s0all+s1all+prot": ["s0_rna_mean", "s0_rna_cls", "s0_rna_max", "s0_prot_mean", "s1_rna_mean", "s1_rna_cls", "s1_rna_max", "s1_prot_mean"],
    "s0s1s2_means": ["s0_rna_mean", "s1_rna_mean", "s2_rna_mean", "s1_prot_mean", "s2_prot_mean", "s0_prot_mean"],
}
for name, spec in specs.items():
    X = load_feats(spec)
    for h, dr, wd, lr, ly in [(512, 0.2, 1e-2, 1e-3, 2), (256, 0.5, 5e-2, 3e-4, 2), (512, 0.5, 1e-1, 3e-4, 1), (1024, 0.6, 1e-1, 1e-4, 2), (128, 0.3, 1e-2, 1e-3, 1)]:
        pv, ptr, rows, npar = train_head(X, y, tr, va, rbp[va], h=h, dropout=dr, wd=wd, lr=lr, layers=ly)
        m = metrics.full(y[va], pv, rbp[va])
        print(f"{name:20s} h={h} dr={dr} wd={wd} lr={lr} L={ly} val_sp={m['overall']['spearman']:.4f} macro={m['macro_spearman']:.4f} train_sp={metrics.basic(y[tr], ptr)['spearman']:.3f} ep={len(rows)}", flush=True)
