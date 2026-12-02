import sys
import pandas as pd
r = pd.read_csv("/home/ec2-user/SageMaker/finalRUN/MODEL/RESULTS/experiment_registry.csv")
c = r[r.family == "CORAL"]
piv = c.pivot_table(index="exp_id", columns="split", values="val_spearman", aggfunc="mean")
print(piv.round(3).to_string())
piv2 = c.pivot_table(index="exp_id", columns="split", values="val_macro_spearman", aggfunc="mean")
print(piv2.round(3).to_string())
cl = r[(r.family != "CORAL") & (r.split == "B")].sort_values("val_spearman", ascending=False).head(8)
print(cl[["exp_id", "family", "val_spearman", "val_macro_spearman"]].to_string())
