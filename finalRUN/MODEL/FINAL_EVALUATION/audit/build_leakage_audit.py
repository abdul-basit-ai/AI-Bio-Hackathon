import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
A = Path(__file__).resolve().parent
reg = pd.read_csv(ROOT / "MODEL/RESULTS/experiment_registry.csv")
reg = reg[reg.status == "Completed"]
SP = ["C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb"]

def tab(exp, splits):
    out = []
    for s in splits:
        r = reg[(reg.exp_id == exp) & (reg.split == s)]
        if len(r) == 0:
            out.append(("-", "-", "-", "-"))
            continue
        v = r.val_macro_spearman.astype(float)
        sd = f"{v.std(ddof=1):.3f}" if len(v) > 1 else "n/a"
        out.append((f"{v.mean():.3f}", sd, str(len(v)), f"{r.val_spearman.astype(float).mean():.3f}"))
    return out

rows = []
for nm, e in [("agnostic_rg_unseen_pooled (PRIMARY)", "GNN_protein_agnostic_cd_agnostic_rg_unseen_pooled"), ("agnostic_rg_global (control)", "GNN_protein_agnostic_cd_agnostic_rg_global"),
              ("existing rel_bbbp_none_head (z target, no scalars)", "GNN_protein_conditioned_rel_bbbp_none_head"), ("existing sage_big_rg_scal (id embedding, NOT valid for held-out protein)", "GNN_ensemble_diversity_sage_big_rg_scal")]:
    t = tab(e, SP)
    rows.append(f"| {nm} | " + " | ".join(f"{a} ({c} seed, sd {b})" if c != "-" else "-" for a, b, c, _ in t) + " |")
val_tab = "| model | " + " | ".join(SP) + " |\n|---|" + "---|" * len(SP) + "\n" + "\n".join(rows)
px = []
for nm, e in [("existing agnostic_scal (rel, identity inverse; 3 seeds)", "GNN_protein_holdout_proxy_agnostic_scal"), ("agnostic_rg_unseen_pooled", "GNN_protein_agnostic_cd_agnostic_rg_unseen_pooled"), ("agnostic_rg_global", "GNN_protein_agnostic_cd_agnostic_rg_global")]:
    t = tab(e, ["Bproxy_PP7", "Bproxy_MS2", "Bproxy_Qb"])
    vals = [float(a) for a, _, _, _ in t if a != "-"]
    px.append(f"| {nm} | " + " | ".join(f"{a} ({c})" if c != "-" else "-" for a, b, c, _ in t) + f" | {np.mean(vals):.3f} |" if vals else f"| {nm} | - | - | - | - |")
px_tab = "| model | held-out PP7 | held-out MS2 | held-out Qb | mean |\n|---|---|---|---|---|\n" + "\n".join(px)
sc = pd.read_csv(A / "check5" / "bproxy_heldout_protein_metrics.csv") if (A / "check5" / "bproxy_heldout_protein_metrics.csv").exists() else None
(A / "check5" / "agnostic_val_table.md").write_text(val_tab + "\n\n" + px_tab + "\n")
print(val_tab)
print(px_tab)

def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("-" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r.values) + " |")
    return "\n".join(lines)

ct = pd.read_csv(A / "check2" / "matrix_frac_test_rows_in_other_train.csv").rename(columns={"test_of": "test of \\ other: train"})
cv = pd.read_csv(A / "check2" / "matrix_frac_test_rows_in_other_val.csv").rename(columns={"test_of": "test of \\ other: val"})
tpl = (A / "leakage_audit_template.txt").read_text()
tpl = tpl.replace("<<CONTAM_TRAIN>>", "Test rows that are TRAIN rows elsewhere\n\n" + md(ct)).replace("<<CONTAM_VAL>>", "Test rows that are VAL rows elsewhere (used for early stopping and model selection)\n\n" + md(cv))
tpl = tpl.replace("<<VAL_TABLE>>", val_tab).replace("<<PROXY_TABLE>>", px_tab)
(ROOT / "MODEL/RESULTS/leakage_audit.md").write_text(tpl)
