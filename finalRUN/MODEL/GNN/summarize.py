import sys
from pathlib import Path

import numpy as np
import pandas as pd

REG = Path(__file__).resolve().parents[1] / "RESULTS" / "experiment_registry.csv"


def table(family):
    r = pd.read_csv(REG)
    r = r[(r.family == family) & (r.status == "Completed")]
    g = r.groupby(["exp_id", "split"]).agg(n=("seed", "count"), spearman=("val_spearman", "mean"), sp_sd=("val_spearman", "std"),
                                           macro=("val_macro_spearman", "mean"), macro_sd=("val_macro_spearman", "std"),
                                           pearson=("val_pearson", "mean"), rmse=("val_rmse", "mean"), r2=("val_r2", "mean"),
                                           train_sp=("train_spearman", "mean"), params=("trainable_params", "first")).reset_index()
    return g.round(4)


if __name__ == "__main__":
    fam = sys.argv[1]
    sp = sys.argv[2] if len(sys.argv) > 2 else None
    t = table(fam)
    if sp:
        t = t[t.split == sp]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(t.sort_values("macro", ascending=False).to_string(index=False))
