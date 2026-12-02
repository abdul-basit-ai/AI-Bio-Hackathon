import json
import textwrap

import numpy as np
import pandas as pd

from fcommon import *

plt = setup_style()
ev = pd.read_csv(RES / "qc_evidence_table.csv")
pr = pd.read_csv(RES / "qc_probe_offset_vs_within.csv").set_index("features")
am = json.load(open(RES / "qc_assay_mismatch.json"))
om = pr.loc["Omni block10 first+protein+RNA (9216)"]
og = pr.loc["GNN pooled vector, locked recipe seed 42 (128)"]
gm = pr[pr.index.str.startswith("GNN")].within_protein_macro_spearman_val
oh = pr.loc["one-hot sequence (108), reference"]

expl = [
    ("Original final-layer representations are weak; intermediate layers are better",
     "Omni final first token 0.268 vs block 10 0.312; CORAL pooler 0.170 (1 seed) vs intermediate 0.287 (macro Spearman, B val, 3 seeds each otherwise)", "demonstrated"),
    ("Adaptation does not give a reliable gain",
     "Omni block 12: +0.004 +- 0.009 vs matched lr-0 control (2 seeds); CORAL last-4 RNA blocks +0.012 +- 0.011 vs frozen (3/3 positive, seed-sd level). Only the settings tried", "demonstrated (tested settings)"),
    ("Frozen pretrained features added to the GNN lower performance",
     "Omni concat -0.038, gated -0.033, CORAL concat/gated -0.095 vs GNN 0.4427; negative in every seed", "demonstrated"),
    ("Why they lower it (overfitting of a 3k-9k-d projection on 16k rows)",
     "stronger regularisation of the pretrained branch was not tried", "hypothesis"),
    ("Pretrained features hold less within-protein linear signal than the raw sequence",
     f"ridge probe, within-protein macro Spearman on val: Omni block 10 {om.within_protein_macro_spearman_val:.2f}, one-hot {oh.within_protein_macro_spearman_val:.2f}, GNN pooled {gm.mean():.2f} (3 seeds)", "demonstrated (linear probe)"),
    ("Omni features encode the protein (between-protein offset), the GNN pooled vector does not",
     f"protein id decodable from Omni features (accuracy {om.protein_id_accuracy_val_logreg_pca128:.2f}, {100*om.variance_share_explained_by_protein_id:.0f}% of variance); GNN pooled {og.protein_id_accuracy_val_logreg_pca128:.2f} (chance 0.33). Removing the offset leaves within-protein probe unchanged (0.284 to 0.269)", "demonstrated"),
    ("Omni pooled-Spearman advantage comes from between-protein calibration",
     "not reproduced by the linear probe (global-target pooled 0.16 below macro 0.28); earlier claim rests on MLP heads", "hypothesis"),
    ("Cross-family blending adds nothing",
     "mean of families 0.424, ridge stack 0.437 vs GNN 3-seed mean prediction 0.456; residual correlations 0.62-0.79", "demonstrated"),
    ("External MS2 affinity: no gain as a feature",
     "trees 0.409 vs 0.409 baseline (3 seeds, avg-rank); ViennaRNA +0.005 (2/3 seeds, not significant)", "demonstrated"),
    ("Affinity library is a local landscape at a censored floor",
     f"{100*am['ext_share_at_detection_floor']:.0f}% of 129,248 labels at detection floor; 3.4% of MS2 rows exact matches; {100*am['ms2_train_val_share_wt_dist_ge8']:.0f}% of MS2 train/val rows are >=8 edits from WT; {100*am['ms2_train_val_share_19nt']:.0f}% are 19 nt", "demonstrated (properties of the data)"),
    ("Binding affinity and the cellular assay disagree on identical sequences",
     f"on exact-match MS2 sequences (n={am['exact_match_rows_train_val_MS2']}, train+val) Spearman {am['spearman_extdG_vs_rscore_MS2']:+.2f} (95% CI {am['spearman_ci_MS2'][0]:+.2f} to {am['spearman_ci_MS2'][1]:+.2f}); PP7 {am['spearman_extdG_vs_rscore_PP7']:+.2f}, Qb {am['spearman_extdG_vs_rscore_Qb']:+.2f}. Cause of the disagreement is a hypothesis", "partly demonstrated"),
    ("Binding-vs-cellular-assay mismatch, short RNAs, pooling losing information explain the null results",
     "no experiment isolates these causes (no fine-tuning on affinity, no unpooled features)", "hypothesis"),
]
pd.DataFrame(expl, columns=["explanation", "evidence", "type"]).to_csv(RES / "qc_explanations_demonstrated_vs_hypothesis.csv", index=False)

sel = ev[~ev.experiment.str.contains("adaptation gain")].reset_index(drop=True)
fig = plt.figure(figsize=(17, 17))
gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.12)
ax = fig.add_subplot(gs[0])
cmap = {"CORAL": "#999999", "Omni": "#CC79A7", "Hybrid": "#D55E00", "External MS2 affinity": "#009E73", "ViennaRNA": "#56B4E9", "Omni features in trees": "#E69F00", "Cross-family ensemble": "#0072B2"}
ys = np.arange(len(sel))[::-1]
for y_, (_, r) in zip(ys, sel.iterrows()):
    c = cmap[r.category]
    multi = r.n_seeds >= 3
    ax.scatter(r.delta_vs_reference, y_, s=70, color=c if multi else "white", edgecolor=c, linewidth=2, zorder=3)
    if r.n_seeds >= 2 and not np.isnan(r.delta_sd_paired):
        ax.plot([r.delta_vs_reference - r.delta_sd_paired, r.delta_vs_reference + r.delta_sd_paired], [y_, y_], color=c, lw=2)
    ax.text(0.03, y_, f"{r.macro_spearman_mean:.3f} vs {r.reference_mean:.3f}  ({r.n_seeds} seed{'s' if r.n_seeds > 1 else ''})", va="center", fontsize=8.5)
ax.axvline(0, color="k", lw=0.8)
ax.axvspan(-0.015, 0.015, color="#999999", alpha=0.15)
ax.set_yticks(ys)
ax.set_yticklabels([f"{r.category}: {r.experiment}" for _, r in sel.iterrows()], fontsize=8.5)
ax.set_xlim(-0.29, 0.16)
ax.set_xlabel("change in validation macro Spearman versus the stated reference (mean; line = +- 1 sd of paired seed differences; open marker = single seed)")
ax.set_title("What was tested: external or pretrained information versus its matched reference (references: rank-gauss GNN 0.443; trees without the feature; best single family)", fontsize=11)
bx = fig.add_subplot(gs[1])
bx.axis("off")
cw = [0.30, 0.52, 0.18]
y0 = 1.0
bx.text(0.0, y0, "Explanation", fontweight="bold", fontsize=10.5, va="top")
bx.text(cw[0], y0, "Evidence", fontweight="bold", fontsize=10.5, va="top")
bx.text(cw[0] + cw[1], y0, "Status", fontweight="bold", fontsize=10.5, va="top")
y = y0 - 0.045
for e_, ev_, ty in expl:
    a = textwrap.wrap(e_, 48)
    b = textwrap.wrap(ev_, 90)
    h = max(len(a), len(b))
    col = "#009E73" if ty.startswith("demonstrated") else ("#E69F00" if ty.startswith("partly") else "#D55E00")
    bx.text(0.0, y, "\n".join(a), fontsize=9, va="top")
    bx.text(cw[0], y, "\n".join(b), fontsize=9, va="top")
    bx.text(cw[0] + cw[1], y, ty, fontsize=9, va="top", color=col, fontweight="bold")
    y -= 0.0165 * h + 0.022
fig.suptitle("Why external information did not help: evidence table (demonstrated versus hypothesis)", fontsize=16, fontweight="bold", y=0.945)
fig.text(0.5, 0.925, "Split B VALIDATION only; macro (per-protein mean) Spearman; seeds 42/123/2026 (trees: 42/123/7). Conclusions are restricted to the models, layers and settings tested.", ha="center", fontsize=10.5)
save(fig, "fig_d_external_information_evidence")
