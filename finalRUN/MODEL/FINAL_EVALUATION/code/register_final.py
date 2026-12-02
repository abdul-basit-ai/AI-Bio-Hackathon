import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from final_specs import *
from MODEL.COMMON import registry

R = pd.read_csv(MODEL / "RESULTS" / "final_test_metrics.csv")
R = R[(R.partition == "test") & R.kind.isin(["single_seed", "ensemble"]) & ~R.split.str.contains("mean3folds")]
n = 0
for r in R.itertuples():
    registry.log({
        "exp_id": f"FINAL_{r.model}", "family": "FINAL_EVALUATION", "arch": r.label, "hypothesis": "locked final held-out test evaluation",
        "split": f"TEST_{r.split}", "seed": r.seed, "status": "Completed", "archive_status": "Archived to S3",
        "val_pearson": round(r.pearson, 4), "val_spearman": round(r.pooled_spearman, 4), "val_r2": round(r.r2, 4), "val_rmse": round(r.rmse, 4),
        "val_mae": round(r.mae, 4), "val_macro_spearman": round(r.macro_spearman, 4), "trainable_params": "" if pd.isna(r.trainable_params) else int(r.trainable_params),
        "local_path": str(FE / "predictions" / r.model),
        "s3_uri": f"s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/FINAL_EVALUATION/predictions/{r.model}",
        "notes": "TEST partition: the val_* columns hold held-out TEST metrics (macro = per-protein Spearman mean; for C/D the held-out protein only)",
    })
    n += 1
print(n)
