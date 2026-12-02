import sys
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent
reg = pd.read_csv(R / "experiment_registry.csv")
num = ["val_pearson", "val_spearman", "val_r2", "val_rmse", "val_mae", "val_macro_spearman", "trainable_params"]
for c in num:
    reg[c] = pd.to_numeric(reg[c], errors="coerce")
done = reg[(reg.status == "Completed") & (reg.family != "INTERPRETABILITY")]
g = done.groupby(["family", "exp_id", "split"]).agg(
    n_seeds=("seed", "nunique"),
    val_macro_spearman=("val_macro_spearman", "mean"),
    val_macro_spearman_sd=("val_macro_spearman", "std"),
    val_spearman=("val_spearman", "mean"),
    val_pearson=("val_pearson", "mean"),
    val_r2=("val_r2", "mean"),
    val_rmse=("val_rmse", "mean"),
    val_mae=("val_mae", "mean"),
    trainable_params=("trainable_params", "max"),
).reset_index()
g.to_csv(R / "model_comparison.csv", index=False)
best = g.sort_values("val_macro_spearman", ascending=False).groupby(["split", "family"]).head(1)
rows = []
for split, d in best.groupby("split"):
    rows.append(f"## {split}\n")
    rows.append("| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |")
    rows.append("|---|---|---|---|---|---|")
    for _, r in d.sort_values("val_macro_spearman", ascending=False).iterrows():
        rows.append(f"| {r.family} | {r.exp_id} | {r.n_seeds} | {r.val_macro_spearman:.3f} | {r.val_spearman:.3f} | {r.val_pearson:.3f} |")
    rows.append("")
(R / "best_models.md").write_text("# Best model per family and split (validation only, mean over seeds)\n\n" + "\n".join(rows) + "\n")
bad = reg[reg.status.isin(["Failed", "Skipped"])]
lines = ["# Failed and skipped experiments\n"]
for _, r in bad.iterrows():
    lines.append(f"- {r.exp_id} | {r.split} | seed {r.seed} | {r.status} | {str(r.notes)[:200]}")
(R / "failed_experiments.md").write_text("\n".join(lines) + "\n")
print(len(g), "rows;", len(bad), "failed/skipped")
