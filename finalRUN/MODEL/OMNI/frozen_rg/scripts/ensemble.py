import sys

sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/OMNI/common")
from omni_lib import *

exp_dirs = sys.argv[1:]
for dpath in exp_dirs:
    ps = [pd.read_csv(p) for p in sorted(Path(dpath).glob("results/B_seed*/predictions_val.csv"))]
    if len(ps) < 2:
        continue
    y = ps[0]["y"].values
    pr = ps[0]["protein"].values
    P = np.mean([p["pred"].values for p in ps], 0)
    m = metrics.full(y, P, pr)
    print(dpath, len(ps), "ens spearman", round(m["overall"]["spearman"], 4), "macro", round(m["macro_spearman"], 4), {k: round(v["spearman"], 3) for k, v in m["per_protein"].items()})
