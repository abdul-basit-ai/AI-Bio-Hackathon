import sys

sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/OMNI/common")
from omni_lib import *
from scipy.stats import spearmanr

a_path, b_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = data.load_table()
A = pd.read_csv(a_path)
B = pd.read_csv(b_path)
M = A.merge(B[["row_id", "pred"]], on="row_id", suffixes=("_a", "_b"))
g = d.loc[M["row_id"], "aptamer_id"].values
ug, inv = np.unique(g, return_inverse=True)
idx = [np.where(inv == i)[0] for i in range(len(ug))]
rng = np.random.default_rng(0)
y, pa, pb = M["y"].values, M["pred_a"].values, M["pred_b"].values
obs = spearmanr(y, pa)[0] - spearmanr(y, pb)[0]
bs = []
for _ in range(500):
    ii = np.concatenate([idx[j] for j in rng.integers(0, len(ug), len(ug))])
    bs.append(spearmanr(y[ii], pa[ii])[0] - spearmanr(y[ii], pb[ii])[0])
res = {"spearman_a": float(spearmanr(y, pa)[0]), "spearman_b": float(spearmanr(y, pb)[0]), "diff": float(obs), "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)), "n": int(len(M)), "groups": int(len(ug))}
print(json.dumps(res))
Path(out).write_text(json.dumps(res, indent=1))
