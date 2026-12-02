import sys, itertools, json
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common")
from head_lib import *

df = data.load_table()
y = df["rscore"].to_numpy(float)
tr, va = data.train_val(sys.argv[1] if len(sys.argv) > 1 else "B")
rbp = df["rbp"].to_numpy()
specs = {
    "A1_pooler": ["pooler"],
    "A1_pooler_margin": ["pooler", "margin"],
    "s0_rna_mean": ["s0_rna_mean"],
    "s0_rna_mean+prot": ["s0_rna_mean", "s0_prot_mean"],
    "s0_rna_all": ["s0_rna_mean", "s0_rna_cls", "s0_rna_max"],
    "s1_rna_mean": ["s1_rna_mean"],
    "s1_rna_mean+prot": ["s1_rna_mean", "s1_prot_mean"],
    "s1_rna_all+prot": ["s1_rna_mean", "s1_rna_cls", "s1_rna_max", "s1_prot_mean"],
    "s2_rna_mean": ["s2_rna_mean"],
    "s2_rna_mean+prot": ["s2_rna_mean", "s2_prot_mean"],
    "s2_rna_all+prot": ["s2_rna_mean", "s2_rna_cls", "s2_rna_max", "s2_prot_mean"],
    "s2_rna_prot_cls": ["s2_rna_mean", "s2_prot_mean", "s2_rna_cls", "s2_prot_cls"],
    "s0s1s2_rna_mean": ["s0_rna_mean", "s1_rna_mean", "s2_rna_mean"],
    "s0s1s2_rna_prot_mean": ["s0_rna_mean", "s1_rna_mean", "s2_rna_mean", "s1_prot_mean", "s2_prot_mean", "s0_prot_mean"],
}
for name, spec in specs.items():
    X = load_feats(spec)
    pv, ptr, rows, npar = train_head(X, y, tr, va, rbp[va])
    m = metrics.full(y[va], pv, rbp[va])
    mt = metrics.basic(y[tr], ptr)
    print(f"{name:26s} d={X.shape[1]:5d} val_sp={m['overall']['spearman']:.4f} macro={m['macro_spearman']:.4f} train_sp={mt['spearman']:.3f} ep={len(rows)}", flush=True)
