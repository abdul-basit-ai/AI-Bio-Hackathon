"""Markdown tables for the README: macro and per-protein Spearman / AUROC by regime. usage: 25_headline_table.py TABLES_DIR OUT_MD"""
import sys
import pandas as pd
T, OUT = sys.argv[1:3]
M = pd.concat([pd.read_csv(f"{T}/metrics_{t}.csv") for t in ("seeds", "ensemble", "ladder1", "finetune")]).drop_duplicates(["regime", "protein", "metric", "model"])
REG = [("random", "random (leaky ref.)"), ("newseq", "A new neighbourhoods"), ("newshape", "B new design classes"), ("lopo", "C new protein"), ("lopo_strict", "D new protein + neighbourhoods")]
NAMES = {"wtdist": "distance to wild type", "gbm_seq": "k-mer boosting", "gbm_seq@tmpl": "k-mer boosting + crystal template", "katz": "Katz-style CNN",
         "katz#tmpl": "Katz-style CNN + crystal template", "katz4": "Katz-style CNN, mean of 4 seeds", "katz4_tmpl": "Katz-style CNN + crystal template, 4 seeds",
         "ens4_data": "ensemble: 4-seed CNN + boosting (data only)", "ens4_tmpl": "ensemble: 4-seed CNN + boosting + crystal template",
         "gbm_seq@cmain": "k-mer boosting + frozen contact model", "ft_main": "fine-tuned pretrained contact model", "ft_scratch": "same net from scratch"}


def cell(m, r, p, metric):
    g = M[(M.model == m) & (M.regime == r) & (M.protein == p) & (M.metric == metric)]
    return f"{g.est.iloc[0]:.3f} [{g.lo.iloc[0]:.2f}, {g.hi.iloc[0]:.2f}]" if len(g) else "-"


lines = ["### Macro-average Spearman with rscore (mean over PP7, MS2, Q$\\beta$; 95% group-bootstrap CI)", "",
         "| model | " + " | ".join(l for _, l in REG) + " |", "|---|" + "---|" * len(REG)]
for m, n in NAMES.items():
    lines.append(f"| {n} | " + " | ".join(cell(m, r, "macro", "spearman") for r, _ in REG) + " |")
lines += ["", "(fine-tuning rows use only the first of the 3 shuffles for regime A, so they are compared with their own twins in `metrics_finetune.csv`)", "",
          "### Per protein, best model (4-seed ensemble + crystal template): Spearman and AUROC for binder vs non-binder", "",
          "| regime | PP7 Spearman | MS2 Spearman | Q$\\beta$ Spearman | PP7 AUROC | MS2 AUROC | Q$\\beta$ AUROC |", "|---|---|---|---|---|---|---|"]
for r, l in REG[1:]:
    lines.append(f"| {l} | " + " | ".join(cell("ens4_tmpl", r, p, "spearman") for p in ("PP7", "MS2", "Qb")) + " | " + " | ".join(cell("ens4_tmpl", r, p, "auroc") for p in ("PP7", "MS2", "Qb")) + " |")
open(OUT, "w").write("\n".join(lines) + "\n")
i = lines.index([l for l in lines if l.startswith("### Per protein")][0])
open(OUT.replace(".md", "_macro.md"), "w").write("\n".join(lines[2:i]) + "\n"); open(OUT.replace(".md", "_perprotein.md"), "w").write("\n".join(lines[i + 2:]) + "\n")
print("\n".join(lines))
