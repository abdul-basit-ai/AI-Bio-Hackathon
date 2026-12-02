import pandas as pd
from style import *

man = ROOT / "Splitdata/v1/manifests"
files = [("A", "A_rna_site"), ("B (primary)", "B_rna_neighbourhood"),
         ("C  hold out PP7", "C_lopo_PP7"), ("C  hold out MS2", "C_lopo_MS2"), ("C  hold out Qb", "C_lopo_Qb"),
         ("D  hold out PP7", "D_dual_cold_PP7"), ("D  hold out MS2", "D_dual_cold_MS2"), ("D  hold out Qb", "D_dual_cold_Qb"),
         ("E", "E_wt_distance")]
rows = []
for lab, f in files:
    m = pd.read_csv(man / f"{f}.csv", usecols=["partition", "protein_id"])
    c = m.partition.value_counts()
    rows.append(dict(split=lab, file=f, train=c.get("train", 0), val=c.get("val", 0), test=c.get("test", 0),
                     excluded=c.get("excluded", 0), total=len(m)))
df = pd.DataFrame(rows)
df.to_csv(DATA / "fig02_partition_counts.csv", index=False)

desc = {"A": "unseen exact RNA (interpolation; near-copies remain)",
        "B (primary)": "unseen sequence neighbourhoods, >=3 edits from other partitions",
        "C": "unseen protein, seen RNAs (3 folds)",
        "D": "unseen protein and unseen neighbourhood (3 folds)",
        "E": "distance to wild type: train <=8, val 9, test >=10 edits"}
cols = {"train": BLUE, "val": ORANGE, "test": AQUA, "excluded": GREY}
fig, ax = plt.subplots(figsize=(13, 6.4))
n = len(df)
for i, r in df.iterrows():
    y = n - 1 - i
    left = 0
    for k in ("train", "val", "test", "excluded"):
        w = r[k] / r.total
        ax.barh(y, w, left=left, height=0.62, color=cols[k], edgecolor="white", linewidth=2)
        if w > 0.04:
            ax.text(left + w / 2, y, f"{int(r[k]):,}", ha="center", va="center", fontsize=8.5,
                    color="white" if k in ("train", "excluded") else INK, fontweight="bold")
        left += w
    key = r.split.split()[0]
    key = "B (primary)" if key == "B" else key
    ax.text(1.015, y, desc.get(r.split) or desc.get(key), va="center", fontsize=9, color=INK2)
ax.set_yticks(range(n))
ax.set_yticklabels(df.split[::-1], fontsize=10.5)
ax.set_xlim(0, 1)
ax.set_xticks([0, .25, .5, .75, 1])
ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("share of the 25,063 measurements (labels show row counts)")
handles = [Rectangle((0, 0), 1, 1, color=cols[k]) for k in cols]
ax.legend(handles, ["train", "validation (used for all model selection)", "test (opened once, after the lock, for the locked evaluation)",
                    "excluded buffer"], loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4, frameon=False, fontsize=10)
ax.set_title("Five split protocols over 25,063 RNA-protein measurements: every manifest covers every row\n"
             "Frozen manifests Splitdata/v1; rows are measurements, not unique RNAs (97% of rows share their RNA with another row)",
             fontsize=12, loc="left")
fig.text(0.02, -0.07, "In C and D the validation rows come from the two development proteins only: validation does not measure unseen-protein transfer, only the held-out protein test rows do.", fontsize=9.5, color=INK2)
fig.subplots_adjust(right=0.62)
save(fig, "fig02_dataset_splits")
print(df.to_string())
