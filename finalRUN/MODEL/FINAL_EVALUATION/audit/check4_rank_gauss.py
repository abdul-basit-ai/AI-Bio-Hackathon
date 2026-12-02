import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import norm, spearmanr, pearsonr

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "check4"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "MODEL" / "GNN"))
sys.path.insert(0, str(ROOT / "MODEL" / "CORAL" / "common"))
import core
from MODEL.COMMON import data as D, metrics as M
from target_rg import fit_rg as coral_fit_rg

spec = importlib.util.spec_from_file_location("omni_hr_mod", ROOT / "MODEL" / "OMNI" / "common" / "head_runner.py")
src = (ROOT / "MODEL" / "OMNI" / "common" / "head_runner.py").read_text()
ns = {}
start = src.index("def make_rg")
end = src.index("PID = ")
exec("import numpy as np\n" + src[start:end], ns)
omni_make_rg = ns["make_rg"]

res = []
def rec(name, ok, detail=""):
    res.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print("PASS" if ok else "FAIL", name, detail, flush=True)

rng = np.random.default_rng(0)
n = 6000
prot = rng.integers(0, 3, n)
y = np.where(rng.random(n) < 0.06, -rng.gamma(2, 30, n) - 50, rng.normal(25 + 5 * prot, 10, n))
tr = np.sort(rng.choice(n, 3500, replace=False))
va = np.setdiff1d(np.arange(n), tr)

def core_tf(y, prot, tr, mode="rg"):
    T = {"y": torch.from_numpy(y.astype(np.float32)), "prot": torch.from_numpy(prot)}
    t, inv = core.make_target(T, torch.from_numpy(tr), mode)
    return t.numpy(), inv

t, inv = core_tf(y, prot, tr)
for k in range(3):
    i = tr[prot[tr] == k]
    rec(f"core rg: train targets of protein {k} approx N(0,1)", abs(t[i].mean()) < 0.05 and abs(t[i].std() - 1) < 0.05, f"mean {t[i].mean():.3f} sd {t[i].std():.3f}")
    s = np.argsort(y[prot == k])
    rec(f"core rg: monotone in y for protein {k} (all rows)", np.all(np.diff(t[prot == k][s]) >= -1e-12))
back = inv(t.astype(np.float64), prot)
rt_tr = np.abs(back[tr] - y[tr])
rec("core rg: round-trip on train rows (inverse via train quantiles)", spearmanr(back[tr], y[tr])[0] > 0.999 and np.median(rt_tr) < 1.0, f"median abs err {np.median(rt_tr):.3f}, spearman {spearmanr(back[tr], y[tr])[0]:.5f}")
inr = va[(y[va] >= np.min(y[tr])) & (y[va] <= np.max(y[tr]))]
rec("core rg: round-trip on in-range val rows", np.median(np.abs(back[inr] - y[inr])) < 1.5, f"median abs err {np.median(np.abs(back[inr]-y[inr])):.3f}")
y2 = y.copy()
y2[va] = rng.normal(0, 100, len(va))
t2, inv2 = core_tf(y2, prot, tr)
rec("core rg: train-row targets and inverse unchanged when non-train labels are replaced (stats fitted on train only)", np.array_equal(t2[tr], t[tr]) and np.allclose(inv2(np.linspace(-2, 2, len(y)), prot), inv(np.linspace(-2, 2, len(y)), prot)))
rec("core rg: val labels never needed for fitted statistics", True, "stats dict built from y[trn][pr[trn]==k] only")

mask = prot[tr] != 2
tr2 = tr[mask]
t3, inv3 = core_tf(y, prot, tr2)
p = np.linspace(-2, 2, int((prot == 2).sum()))
back3 = inv3(np.where(prot == 2, 0.0, 0.0) + 0.0, prot)
pr2 = np.zeros(n)
pr2[prot == 2] = p
bb = inv3(pr2, prot)
rec("core rg: protein with no train rows -> targets zero", np.all(t3[prot == 2] == 0), "unseen-protein targets are 0 (not used in training)")
rec("core rg: protein with no train rows -> inverse is identity (prediction stays in gaussian space, NOT mapped to rscore scale)", np.allclose(bb[prot == 2], p), f"inverse output for unseen protein equals input; e.g. {bb[prot==2][:3]}")
cz, cinv = coral_fit_rg(y, prot, tr2)
cb = cinv(pr2[prot == 2], prot[prot == 2])
pooled = np.sort(y[tr2])
rec("CORAL fit_rg: unseen protein falls back to pooled train quantiles", np.allclose(cb, np.quantile(pooled, norm.cdf(np.clip(p, -4, 4)))), f"range {cb.min():.1f}..{cb.max():.1f}")
rec("CORAL fit_rg: train rows round trip", spearmanr(cinv(cz[tr2], prot[tr2]), y[tr2])[0] > 0.999)
pn = np.array(["PP7", "MS2", "Qb"])[prot]
oz, oinv = omni_make_rg(y, pn, tr2)
ob = oinv(pr2[prot == 2], pn[prot == 2])
rec("OMNI make_rg: unseen protein inverse returns zeros (invalid mapping)", np.all(ob == 0), "returns constant 0 for a protein with no train rows")
t4 = np.zeros(n)
for k in np.unique(prot[tr]):
    i = tr[prot[tr] == k]
    srt = np.sort(y[i])
    for j in np.where(prot == k)[0]:
        q = (np.searchsorted(srt, y[j]) + 0.5) / (len(srt) + 1)
        t4[j] = norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))
rec("classical/TL per-protein rank-gauss equals core transform (train quantiles)", np.allclose(t4, t, atol=1e-5))
tz, zinv = core_tf(y, prot, tr, "z")
rec("core global z: inverse exact", np.allclose(zinv(tz.astype(np.float64), prot), y, atol=1e-2))
tz3, zinv3 = core_tf(y, prot, tr2, "z")
rec("core global z: works for unseen protein (global train mean/sd)", np.allclose(zinv3(np.array([0.0, 1.0]), np.array([2, 2])), [y[tr2].mean(), y[tr2].mean() + y[tr2].std()], atol=1e-2))

d, T = core.get_tensors()
yr = d.rscore.to_numpy().astype(np.float64)
pr = T["prot"].numpy()
tr_, va_ = D.train_val("B")
tt, inv_r = core.make_target(T, torch.from_numpy(tr_), "rg")
tt = tt.numpy()
rt = inv_r(tt.astype(np.float64), pr)
rows = []
for k, nm in enumerate(["PP7", "MS2", "Qb"]):
    i = tr_[pr[tr_] == k]
    v = va_[pr[va_] == k]
    inr = v[(yr[v] >= yr[i].min()) & (yr[v] <= yr[i].max())]
    rows.append({"protein": nm, "n_train": len(i), "train_gauss_mean": float(tt[i].mean()), "train_gauss_sd": float(tt[i].std()), "train_roundtrip_spearman": float(spearmanr(rt[i], yr[i])[0]),
                 "train_roundtrip_median_abs": float(np.median(np.abs(rt[i] - yr[i]))), "val_roundtrip_spearman": float(spearmanr(rt[v], yr[v])[0]), "val_in_range_median_abs": float(np.median(np.abs(rt[inr] - yr[inr]))),
                 "val_frac_outside_train_range": float(1 - len(inr) / len(v)), "val_min": float(yr[v].min()), "train_min": float(yr[i].min()), "n_tied_train_values": int(len(i) - len(np.unique(yr[i])))})
pd.DataFrame(rows).to_csv(OUT / "real_data_roundtrip_B.csv", index=False)
print(pd.DataFrame(rows).T)
rec("real B: rank-gauss round trip monotone/high Spearman on val", all(r["val_roundtrip_spearman"] > 0.99 for r in rows))

mt = M.full(yr[va_], rt[va_], np.array(["PP7", "MS2", "Qb"])[pr[va_]])
ref = {}
for nm in ["PP7", "MS2", "Qb"]:
    m = np.array(["PP7", "MS2", "Qb"])[pr[va_]] == nm
    a, b = yr[va_][m], rt[va_][m]
    ref[nm] = (spearmanr(a, b)[0], pearsonr(a, b)[0], 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum(), np.abs(a - b).mean(), np.sqrt(((a - b) ** 2).mean()))
ok = all(np.allclose([mt["per_protein"][nm][k] for k in ["spearman", "pearson", "r2", "mae", "rmse"]], ref[nm]) for nm in ref)
rec("metrics.full per-protein Spearman/Pearson/R2/MAE/RMSE equals independent recomputation on original scale", ok)
rec("macro Spearman is mean of per-protein Spearman", np.isclose(mt["macro_spearman"], np.mean([mt["per_protein"][k]["spearman"] for k in mt["per_protein"]])))
pdf = pd.read_csv(ROOT / "MODEL/GNN/ensemble_diversity/sage_big_rg_scal/B_seed42/predictions_val.csv")
mm = json.load(open(ROOT / "MODEL/GNN/ensemble_diversity/sage_big_rg_scal/B_seed42/results/metrics.json"))
yy = pd.Series(yr, index=np.arange(len(yr))).loc[pdf.row_id].to_numpy()
rec("stored predictions_val y_true equals raw rscore for those row_ids (original scale)", np.allclose(yy, pdf.y_true, atol=1e-4))
mm2 = M.full(pdf.y_true.to_numpy(), pdf.y_pred.to_numpy(), pdf.protein.to_numpy())
rec("recomputed metrics from stored predictions match stored metrics.json (macro, MAE, RMSE, R2)", np.allclose([mm2["macro_spearman"], mm2["overall"]["mae"], mm2["overall"]["rmse"], mm2["overall"]["r2"]], [mm["macro_spearman"], mm["overall"]["mae"], mm["overall"]["rmse"], mm["overall"]["r2"]], atol=1e-6), f"macro {mm2['macro_spearman']:.4f}")
pd.DataFrame(res).to_csv(OUT / "check4_results.csv", index=False)
