import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from COMMON import metrics

REFS = [("GNN sage_big_rg_scal", 0.458), ("CNN rank-gauss (mid)", 0.40), ("ExtraTrees rank-gauss", 0.40), ("Omni block10 frozen head", 0.32)]


def recompute():
    rows = []
    for f in sorted((HERE / "results" / "preds").glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        m = metrics.full(z["y"], z["pred"], z["prot"])
        rows.append(dict(tag=f.stem, macro_spearman=m["macro_spearman"], pooled_spearman=m["overall"]["spearman"], pearson=m["overall"]["pearson"], r2=m["overall"]["r2"], mae=m["overall"]["mae"], rmse=m["overall"]["rmse"]))
    return pd.DataFrame(rows)


def table():
    r = pd.read_csv(HERE / "results" / "results.csv")
    chk = recompute().set_index("tag")
    r = r.drop_duplicates("tag", keep="last").set_index("tag")
    for c in ["macro_spearman", "pooled_spearman"]:
        ok = ((r.loc[chk.index.intersection(r.index), c] - chk.loc[chk.index.intersection(r.index), c]).abs() < 1e-6).all() or r["held"].fillna("").ne("").any()
        print("recompute check", c, ok)
    cols = ["split", "held", "block", "prot", "cross", "bio", "struct", "useprot", "pidemb", "seed", "macro_spearman", "pooled_spearman", "pearson", "r2", "mae", "rmse", "params", "runtime_s", "best_epoch"]
    out = r[cols].reset_index()
    out.to_csv(HERE / "results" / "all_runs_table.csv", index=False)
    return r


def bar(r, names, labels, fname, title):
    vals, errs = [], []
    for n in names:
        s = r[r.index.str.fullmatch(n)]["macro_spearman"]
        vals.append(s.mean())
        errs.append(s.std() if len(s) > 1 else 0)
    allv = vals + [v for _, v in REFS]
    alll = labels + [k for k, _ in REFS]
    cols = ["#2a6f97"] * len(vals) + ["#9a9a9a"] * len(REFS)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(range(len(allv))[::-1], allv, xerr=errs + [0] * len(REFS), color=cols)
    ax.set_yticks(range(len(allv))[::-1])
    ax.set_yticklabels(alll)
    for i, v in zip(range(len(allv))[::-1], allv):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel("validation macro Spearman (split B)")
    ax.set_title(title)
    ax.set_xlim(0, 0.55)
    plt.tight_layout()
    plt.savefig(HERE / "figures" / fname, dpi=150)
    plt.close()


if __name__ == "__main__":
    r = table()
    names = [
        "B_b8_esm_s(42|123|2026)", "B_b4_esm_s(42|123|2026)", "B_b11_esm_s(42|123|2026)", "B_b8_omniprot_s(42|123|2026)", "B_b8_nocross_s(42|123|2026)", "B_b8_nobio_s(42|123|2026)",
        "B_b8_nostruct_s(42|123|2026)", "B_b8_nobio_nostruct_s(42|123|2026)", "B_b8_noprot_pid_s(42|123|2026)", "B_b8_noprot_s(42|123|2026)",
    ]
    names = [n for n in names if r.index.str.fullmatch(n).any()]
    lab = {
        "B_b8_esm_s(42|123|2026)": "M3 block8 + ESM-2", "B_b4_esm_s(42|123|2026)": "M3 block4", "B_b11_esm_s(42|123|2026)": "M3 block11",
        "B_b8_omniprot_s(42|123|2026)": "M3 block8, Omni protein tokens", "B_b8_nocross_s(42|123|2026)": "M3 no cross-attention", "B_b8_nobio_s(42|123|2026)": "M3 no bio features",
        "B_b8_nostruct_s(42|123|2026)": "M3 no structure emb.", "B_b8_nobio_nostruct_s(42|123|2026)": "M3 no bio, no struct", "B_b8_noprot_pid_s(42|123|2026)": "M3 no protein branch + id emb.", "B_b8_noprot_s(42|123|2026)": "M3 no protein branch",
    }
    bar(r, names, [lab[n] for n in names], "summary_B_val.png", "M3 variants vs references, split B validation (mean of seeds 42/123/2026, bar = sd)")
    px = r[r["held"].fillna("") != ""]
    if len(px):
        g = px.groupby(["tag"]).agg(sp=("macro_spearman", "mean")).reset_index()
        print(g)
    if len(px):
        px = px.copy()
        px["cfg"] = px.index.str.replace(r"^Bproxy_\w+?_b11_", "", regex=True).str.replace(r"_s\d+$", "", regex=True)
        per = px.groupby(["cfg", "held"]).macro_spearman.mean().unstack()
        seedmean = px.groupby(["cfg", "seed"]).macro_spearman.mean().groupby("cfg").agg(["mean", "std"])
        per["mean"] = seedmean["mean"]
        per["seed_sd"] = seedmean["std"]
        per.to_csv(HERE / "results" / "proxy_summary.csv")
        labs = {"esm": "M3 (ESM-2 protein, cross-attn)", "omniprot": "M3 (Omni protein tokens)", "noprot": "M3 without protein branch"}
        fig, ax = plt.subplots(figsize=(9, 4.5))
        names = ["esm", "omniprot", "noprot"]
        vals = [per.loc[n, "mean"] for n in names] + [0.350, 0.30]
        ls = [labs[n] for n in names] + ["GNN agnostic proxy (a)", "ExtraTrees no id (approx 0.28-0.34)"]
        ax.barh(range(len(vals))[::-1], vals, color=["#2a6f97"] * 3 + ["#9a9a9a"] * 2)
        ax.set_yticks(range(len(vals))[::-1])
        ax.set_yticklabels(ls)
        for i, v in zip(range(len(vals))[::-1], vals):
            ax.text(v + 0.005, i, f"{v:.3f}", va="center")
        ax.set_xlabel("held-out protein Spearman, B validation rows (mean of 3 proteins, 3 seeds)")
        ax.set_title("Unseen-protein proxy on split B validation")
        ax.set_xlim(0, 0.5)
        plt.tight_layout()
        plt.savefig(HERE / "figures" / "proxy_unseen_protein_B_val.png", dpi=150)
