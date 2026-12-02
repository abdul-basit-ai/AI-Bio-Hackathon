import numpy as np
import pandas as pd
from style import *

ext = pd.read_csv(ROOT / "MODEL/TRANSFER_LEARNING/data/ms2_ext.csv")
d = pd.read_csv(ROOT / "rawdata/interactions.csv", usecols=["rbp", "aptamer_rna", "site_length", "edit_dist_ms2"])
ms2 = d[d.rbp == "MS2"]
ov = pd.read_csv(ROOT / "MODEL/TRANSFER_LEARNING/audit/row_overlap.csv")
floor = ext.neg_dG.round(2).mode().iloc[0]
at_floor = (ext.neg_dG.round(2) == floor).mean()
stats = dict(n_ext=len(ext), n_ms2_rows=len(ms2), ext_at_floor_share=at_floor, ext_floor_value=floor,
             ms2_19nt_share=(ms2.site_length == 19).mean(), ms2_ed_median=ms2.edit_dist_ms2.median(),
             ext_ed_median=ext.hamming.median(), ms2_exact_in_ext=(ov[ov.rbp == "MS2"].ext_exact).mean(),
             ms2_within2_in_ext=(ov[ov.rbp == "MS2"].ext_min_lev <= 2).mean(),
             ms2_19nt_le6=((ms2.site_length == 19) & (ms2.edit_dist_ms2 <= 6)).mean())
pd.Series(stats).to_csv(DATA / "fig11_cross_assay_stats.csv", header=["value"])
print(stats)

fig, axs = plt.subplots(1, 4, figsize=(15, 4.9), gridspec_kw=dict(width_ratios=[1.4, 1, 0.9, 1.1], wspace=0.35))
ax = axs[0]
bins = np.arange(-0.5, 21.5, 1)
for dat, c, lab in [(ext.hamming, GREEN, "external Buenrostro MS2 library"), (ms2.edit_dist_ms2, ORANGE, "hackathon MS2 rows")]:
    h, _ = np.histogram(dat, bins=bins)
    ax.step(np.arange(0, 21), h / h.sum(), where="mid", color=c, lw=2.4)
    ax.fill_between(np.arange(0, 21), h / h.sum(), step="mid", color=c, alpha=0.15)
ax.text(2.6, 0.30, f"external library\nn={len(ext):,}\nmedian {ext.hamming.median():.0f} edits", color=GREEN, fontsize=9.5, fontweight="bold")
ax.text(11.2, 0.155, f"hackathon MS2\nn={len(ms2):,}\nmedian {ms2.edit_dist_ms2.median():.0f} edits", color=ORANGE, fontsize=9.5, fontweight="bold")
ax.set_xlabel("edit distance to the MS2 wild-type hairpin")
ax.set_ylabel("share of sequences")
ax.set_title("(a) Distance from wild type", fontsize=11, loc="left")
ax = axs[1]
L = np.arange(14, 28)
hl = ms2.site_length.value_counts(normalize=True).reindex(L, fill_value=0)
ax.bar(L, hl.values, color=ORANGE, width=0.7, label="hackathon MS2")
ax.bar([19], [1.0], color=GREEN, width=0.35, alpha=0.9, label="external")
ax.set_ylim(0, 1.08)
ax.text(18.6, 0.94, "external: 100%\nare 19 nt", color=GREEN, fontsize=9, fontweight="bold", ha="right", va="top")
ax.text(19.5, hl[19] + 0.03, f"{hl[19]*100:.0f}%", color=ORANGE, fontsize=9, ha="left", fontweight="bold")
ax.set_xlabel("RNA length (nt)")
ax.set_ylabel("share of sequences")
ax.set_title("(b) Length", fontsize=11, loc="left")
ax = axs[2]
vals = [at_floor, 1 - at_floor]
ax.bar([0], [vals[0]], color=GREY, width=0.6)
ax.bar([0], [vals[1]], bottom=[vals[0]], color=GREEN, width=0.6)
ax.text(0, vals[0] / 2, f"{vals[0]*100:.0f}%\nat detection\nfloor\n({floor:.2f} kT)", ha="center", va="center", fontsize=9.5, color=INK)
ax.text(0, 1.03, f"{vals[1]*100:.0f}% above floor", ha="center", fontsize=9.5, color=GREEN, fontweight="bold")
ax.set_ylim(0, 1.12)
ax.set_xlim(-0.6, 0.6)
ax.set_xticks([])
ax.set_ylabel("share of external variants")
ax.set_title("(c) Censored affinity", fontsize=11, loc="left")
ax = axs[3]
items = [("19 nt", stats["ms2_19nt_share"]), ("19 nt and <=6\nedits from WT", stats["ms2_19nt_le6"]),
         ("within 2 edits of\nan external variant", stats["ms2_within2_in_ext"]), ("exact match in\nexternal library", stats["ms2_exact_in_ext"])]
for i, (lab, v) in enumerate(items):
    ax.barh(i, v, color=ORANGE, height=0.55)
    ax.text(v + 0.01, i, f"{v*100:.1f}%", va="center", fontsize=9.5, fontweight="bold", color=ORANGE)
ax.set_yticks(range(4))
ax.set_yticklabels([i[0] for i in items], fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, 0.4)
ax.set_xlabel("share of hackathon MS2 rows")
ax.set_title("(d) Overlap with the library", fontsize=11, loc="left")
for a in axs:
    a.grid(axis="y" if a is not axs[3] else "x", color=GRID)
    a.set_axisbelow(True)
fig.suptitle("Cross-assay mismatch: the in-vitro MS2 affinity library (Buenrostro 2014) is a narrow, censored landscape around wild type; the hackathon rows are not",
             x=0.01, ha="left", fontsize=12.5, y=1.03)
fig.text(0.01, -0.04, "Sequences only; no rscore or affinity labels are shown. Affinity is -dG in kT (Table S2); rscore is an in-cell repression score, not an affinity.\n"
         "Outcome of using it as a feature (split B validation, no gain) is in MODEL/TRANSFER_LEARNING/FINDINGS.md.", fontsize=9, color=INK2, va="top")
save(fig, "fig11_cross_assay_mismatch")
