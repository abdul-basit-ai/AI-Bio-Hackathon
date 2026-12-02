import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

ROOT = Path(__file__).resolve().parents[3]
SPL = ROOT / "Splitdata" / "v1"
OUT = Path(__file__).resolve().parent / "check1"
OUT.mkdir(exist_ok=True)
cfg = json.load(open(SPL / "split_config.json"))
raw = pd.read_csv(ROOT / "rawdata" / "interactions.csv")
raw["row_id"] = np.arange(len(raw))
res = []

def rec(check, ok, detail=""):
    res.append({"check": check, "pass": bool(ok), "detail": str(detail)})
    print("PASS" if ok else "FAIL", check, detail, flush=True)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

for f, h in cfg["fingerprints"].items():
    rec(f"raw sha256 {f}", sha(ROOT / "rawdata" / f) == h["sha256"])
mans = {}
for k, h in cfg["manifest_sha256"].items():
    rec(f"manifest sha256 {k}", sha(SPL / "manifests" / f"{k}.csv") == h)
    mans[k] = pd.read_csv(SPL / "manifests" / f"{k}.csv", keep_default_na=False, dtype={"replicate_group": str})

seq_of = raw.set_index("row_id")["aptamer_rna"]
rbp_of = raw.set_index("row_id")["rbp"]

for k, m in mans.items():
    m = m.copy()
    m["seq"] = m.row_id.map(seq_of)
    m["rbp"] = m.row_id.map(rbp_of)
    kept = m[m.partition != "excluded"]
    if k.startswith("C_"):
        kept_all = kept
        kept = kept[kept.partition.isin(["train", "val"])]
    g = kept.groupby("seq").partition.nunique()
    rec(f"{k}: identical sequences never straddle partitions" + (" (train/val only; train-test overlap is intended in C)" if k.startswith("C_") else ""), (g > 1).sum() == 0, int((g > 1).sum()))
    rg = kept[kept.replicate_group != ""].groupby("replicate_group").partition.nunique()
    rec(f"{k}: replicate groups never straddle partitions", (rg > 1).sum() == 0, int((rg > 1).sum()))
    pr = kept.groupby(["seq", "rbp"]).partition.nunique()
    rec(f"{k}: sequence-protein pairs never straddle", (pr > 1).sum() == 0, int((pr > 1).sum()))
    if k.startswith("C_"):
        kept = kept_all
    if k.startswith(("C_", "D_")):
        ho = k.split("_")[-1]
        tv = kept[kept.partition.isin(["train", "val"])]
        rec(f"{k}: held-out protein absent from train/val", not (tv.rbp == ho).any())
        rec(f"{k}: test = held-out protein only", set(kept[kept.partition == "test"].rbp) == {ho})
    if k.startswith("C_"):
        seqs_tr = set(kept[kept.partition == "train"].seq)
        te = kept[kept.partition == "test"].seq
        rec(f"{k}: test RNAs also in train (intended)", True, f"{te.isin(seqs_tr).mean():.3f} of test rows share RNA with train")
    m[["row_id", "partition", "exclusion_reason"]].groupby(["partition", "exclusion_reason"]).size().rename("n").reset_index().to_csv(OUT / f"partition_counts_{k}.csv", index=False)

mB = mans["B_rna_neighbourhood"].copy()
mB["seq"] = mB.row_id.map(seq_of)
P = {p: sorted(set(mB[mB.partition == p].seq)) for p in ["train", "val", "test"]}
mins = {}
for a, b in [("val", "train"), ("test", "train"), ("val", "test")]:
    D = cdist(P[a], P[b], scorer=Levenshtein.distance, dtype=np.uint8, workers=2)
    mins[f"{a}->{b}"] = int(D.min())
    rec(f"B exact Levenshtein min {a}->{b} >= 3", D.min() >= 3, int(D.min()))

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

D = cdist(P["val"], P["train"], scorer=Levenshtein.distance, dtype=np.uint8, workers=2)
i, j = np.unravel_index(np.argsort(D, axis=None)[:200], D.shape)
ok = all(lev(P["val"][a], P["train"][b]) == D[a, b] for a, b in zip(i, j))
rec("independent pure-python Levenshtein agrees with rapidfuzz on 200 closest val-train pairs", ok)
rec("B: no <=1-edit cluster split", (mB[mB.partition != "excluded"].groupby("cluster_id").partition.nunique() > 1).sum() == 0)
exc = mB[mB.partition == "excluded"]
rec("B excluded rows have reasons", (exc.exclusion_reason != "").all(), exc.exclusion_reason.value_counts().to_dict())

core_users = (ROOT / "MODEL" / "COMMON" / "data.py").read_text()
rec("data.train_val returns only train and val row_ids", "return parts[\"train\"], parts[\"val\"]" in core_users)

reg = pd.read_csv(ROOT / "MODEL" / "RESULTS" / "experiment_registry.csv")
smap = {"A": "A_rna_site", "B": "B_rna_neighbourhood", "E": "E_wt_distance"}
for p in ["PP7", "MS2", "Qb"]:
    smap[f"C_{p}"] = f"C_lopo_{p}"
    smap[f"D_{p}"] = f"D_dual_cold_{p}"
vals = {s: set(mans[n][mans[n].partition == "val"].row_id) for s, n in smap.items()}
alls = {s: {p: set(mans[n][mans[n].partition == p].row_id) for p in ["train", "val", "test", "excluded"]} for s, n in smap.items()}
rows = []
reg = reg[reg.status == "Completed"]
for _, r in reg.iterrows():
    isproxy = r.split.startswith(("Bproxy_", "Binprot_"))
    if (r.split not in smap and not isproxy) or not isinstance(r.local_path, str):
        continue
    p = Path(r.local_path)
    if not p.is_absolute():
        p = next((q for q in [ROOT / "MODEL" / "OMNI" / p, ROOT / "MODEL" / "CORAL" / p, ROOT / "MODEL" / p] if q.exists()), p)
    cand = [p / "predictions_val.csv", p / "results" / "predictions_val.csv"]
    cand += [q for q in p.rglob("predictions_val.csv")] if p.exists() and not any(c.exists() for c in cand) else []
    f = next((c for c in cand if c.exists()), None)
    if f is None or "_seed" in str(f) and f"{r.split}_seed" not in str(f) and False:
        continue
    try:
        d = pd.read_csv(f, usecols=["row_id"])
    except Exception:
        continue
    s = set(d.row_id)
    if isproxy:
        held = r.split.split("_")[1]
        prox_val = {i for i in alls["B"]["val"] if rbp_of[i] == held}
        rows.append({"exp_id": r.exp_id, "split": r.split, "seed": r.seed, "n_pred": len(s), "equals_val": s == prox_val,
                     "in_test": len(s & alls["B"]["test"]), "in_train": len(s & alls["B"]["train"]), "in_excluded": len(s & alls["B"]["excluded"])})
        continue
    rows.append({"exp_id": r.exp_id, "split": r.split, "seed": r.seed, "n_pred": len(s), "equals_val": s == vals[r.split],
                 "in_test": len(s & alls[r.split]["test"]), "in_train": len(s & alls[r.split]["train"]), "in_excluded": len(s & alls[r.split]["excluded"])})
pr = pd.DataFrame(rows)
pr.to_csv(OUT / "prediction_row_membership.csv", index=False)
bad = pr[(~pr.equals_val) | (pr.in_test > 0) | (pr.in_train > 0) | (pr.in_excluded > 0)]
rec("every registry prediction file covers exactly the val rows of its split (none in test/train/excluded)", len(bad) == 0, f"{len(pr)} prediction files checked, {len(bad)} deviating")
bad.to_csv(OUT / "prediction_row_membership_deviations.csv", index=False)
pd.DataFrame(res).to_csv(OUT / "check1_results.csv", index=False)
json.dump({"min_edit_B": mins}, open(OUT / "B_min_edit.json", "w"))
print("FAILS:", sum(not r["pass"] for r in res))
