"""Design stage: GNRPA vs best-of-N random sampling under the same evaluation budget, search model A, judged by independent oracle B.
usage: 14_design.py DATA_DIR OUT_DIR [--budget 3000] [--seeds 8]"""
import argparse, os, sys, time, json
import numpy as np, pandas as pd, RNA
from joblib import Parallel, delayed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import assay, baselines, design, gnrpa, outside
ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--budget", type=int, default=3000); ap.add_argument("--seeds", type=int, default=8)
ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--bp_penalty", type=float, default=3.0)
ap.add_argument("--methods", default="gnrpa,gnrpa_tmplprior,random"); ap.add_argument("--trust_free", type=int, default=3, help="edits to the nearest model-A training hairpin that cost nothing (trust methods)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
df = assay.load_table(a.data); hp = dict(np.load(f"{a.data}/assay/hairpins.npz")); ids = list(hp["ids"]); hp_index = {x: i for i, x in enumerate(ids)}
D = assay.hairpin_edit_matrix(list(hp["seq"]), cache=f"{a.data}/cache/hairpin_edit.npy")
out_npz = dict(np.load(f"{a.data}/cache/outside.npz"))
# disjoint halves of the library (clusters of look-alike hairpins stay together)
rng = np.random.RandomState(7); hrow = df.aptamer_id.map(hp_index).values
hs = np.unique(hrow); cl = dict(zip(hs, assay.leader_clusters(D[np.ix_(hs, hs)], 9, rng)))
half = assay._folds_from_groups(np.array([cl[x] for x in hrow]), 2, rng)
rowsA, rowsB = np.where(half == 0)[0], np.where(half == 1)[0]
print("half A rows", len(rowsA), "half B rows", len(rowsB), flush=True)
A = design.ModelA(a.data, df, rowsA, out_npz)
templ = A.templates; WT = {p: design.wt_structure(df, p) for p in assay.PROTEINS}
print("anatomies:", {p: WT[p][1] for p in WT}, flush=True)


libA = np.array(sorted({df.aptamer_rna.values[i] for i in rowsA}))


def run_one(method, target, seed):
    wt, struct = WT[target]
    # objective = predicted specificity (target minus best other protein) minus a penalty for every base pair by which the sequence's
    # minimum-free-energy fold differs from the intended hairpin: a 'design' that does not fold into the anatomy is not a valid hairpin
    fn = lambda s: float(A.specificity([s], struct, target)[0][0]) - a.bp_penalty * RNA.bp_distance(RNA.fold(s)[0], struct)
    if method.endswith("_trust"):        # trust region: designs more than `trust_free` edits from every model-A training hairpin are penalised 1 per extra edit
        from rapidfuzz.process import cdist as _cd
        base = fn
        fn = lambda s: base(s) - max(0, int(_cd([s], libA, scorer=assay.Levenshtein.distance, dtype=np.int16)[0].min()) - a.trust_free)
    ev = gnrpa.BudgetedEvaluator(fn, a.budget)
    if method in ("gnrpa", "gnrpa_trust"):
        seq, sc = gnrpa.GNRPA(struct, ev, seed).run(level=2, max_iter=10, late_stop=60)
    elif method == "gnrpa_tmplprior":     # prior: keep the wild-type nucleotide at base-contacting template positions
        wm = templ[target][2]; prior = {i: {wt[i]: 2.0} for i in range(len(wt)) if wm[i, 0] > 0 and struct[i] == "."}
        for i in range(len(wt)):
            if wm[i, 0] > 0 and struct[i] == "(":
                j = gnrpa.match_brackets(struct)[i]; prior[i] = {wt[i] + wt[j]: 2.0}
        seq, sc = gnrpa.GNRPA(struct, ev, seed, prior=prior).run(level=2, max_iter=10, late_stop=60)
    else:
        seq, sc = gnrpa.random_search(struct, ev, seed)
    return dict(method=method, target=target, seed=seed, seq=seq, structure=struct, score_A=sc, evals=ev.n)


t0 = time.time()
jobs = [(m, t, s) for t in assay.PROTEINS for m in a.methods.split(",") for s in range(a.seeds)]
res = Parallel(n_jobs=a.jobs)(delayed(run_one)(*j) for j in jobs)
R = pd.DataFrame(res); print("search done", f"{(time.time() - t0) / 60:.1f} min", flush=True)
# oracle B: Katz CNN on the other half of the library
allseq = R.seq.tolist()
dd = pd.DataFrame(dict(aptamer_rna=allseq, structure=R.structure, prefix="C", suffix="T", protein="PP7"))
Xall = np.concatenate([baselines.katz_inputs(df), baselines.katz_inputs(dd)])
yfull = np.concatenate([df.y.values.astype(np.float32), np.zeros(len(dd), np.float32)])
te = np.arange(len(df), len(df) + len(dd)); predB = {}
pidx = df.protein.map({p: i for i, p in enumerate(assay.PROTEINS)}).values
for pi, p in enumerate(assay.PROTEINS):
    tr = rowsB[pidx[rowsB] == pi]
    predB[p] = baselines._fit_katz(Xall, None, yfull, tr, te)
    print("oracle B trained for", p, flush=True)
for p in assay.PROTEINS: R[f"B_{p}"] = predB[p]
R["B_spec"] = [R.loc[i, f"B_{r.target}"] - max(R.loc[i, f"B_{q}"] for q in assay.PROTEINS if q != r.target) for i, r in R.iterrows()]
# model A predictions per protein, novelty, fold check
import RNA
pa = {p: [] for p in assay.PROTEINS}
for s, st in zip(R.seq, R.structure):
    pr = A.predict([s], st)
    for p in assay.PROTEINS: pa[p].append(float(pr[p][0]))
for p in assay.PROTEINS: R[f"A_{p}"] = pa[p]
R["mfe_matches_design"] = [RNA.fold(s)[0] == st for s, st in zip(R.seq, R.structure)]
lib = df.drop_duplicates("aptamer_id").aptamer_rna.tolist()
R["dist_to_library"], nn = design.nearest_library(R.seq.tolist(), lib)
R["dist_to_wt"] = [assay.Levenshtein.distance(s, WT[t][0]) for s, t in zip(R.seq, R.target)]
R.to_csv(f"{a.out}/designs.csv", index=False)
R["valid"] = R.mfe_matches_design
R.to_csv(f"{a.out}/designs.csv", index=False)
V = R[R.valid]
print("valid designs:", R.groupby(["target", "method"]).valid.mean().round(2).to_dict())
summ = R.groupby(["target", "method"]).agg(valid=("valid", "mean"),score_A=("score_A", "mean"), B_spec=("B_spec", "mean"), B_spec_sd=("B_spec", "std"),
                                           dist_lib=("dist_to_library", "mean"), dist_wt=("dist_to_wt", "mean"), n=("seed", "count")).round(2)
print(summ.to_string()); summ.to_csv(f"{a.out}/summary.csv")
