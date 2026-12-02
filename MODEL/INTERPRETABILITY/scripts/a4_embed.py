import sys
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from style import plt

z = np.load(RES / "gnn_attr_arrays.npz", allow_pickle=True)
df = data.load_table()
va = z["row_ids"]
prot = z["prot"].astype(str)
y = df.rscore.to_numpy()[va]
yp = np.zeros(len(y))
for q in PROTS:
    m = prot == q
    yp[m] = (rankdata(y[m]) - 0.5) / m.sum()
design = df.design_class.to_numpy()[va]
out = {}
fig, axs = plt.subplots(2, 3, figsize=(17, 10.5))
for r, (key, ttl) in enumerate([("pooled", "pooled graph vector (RNA only, before protein id)"), ("hidden", "head hidden layer (after protein id)")]):
    E = z[key]
    E = (E - E.mean(0)) / (E.std(0) + 1e-6)
    pca = PCA(n_components=10, random_state=0).fit(E)
    P2 = pca.transform(E)
    ts = TSNE(n_components=2, perplexity=40, init="pca", random_state=0, n_jobs=2).fit_transform(P2)
    np.save(RES / f"tsne_{key}.npy", ts)
    out[key] = {"pca_var_ratio_first3": pca.explained_variance_ratio_[:3].tolist()}
    ax = axs[r, 0]
    for q in PROTS:
        m = prot == q
        ax.scatter(P2[m, 0], P2[m, 1], s=6, alpha=0.5, color=COL[q], label=q, rasterized=True)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    ax.set_title(f"PCA, {ttl}", fontsize=10)
    ax.legend(markerscale=3)
    ax = axs[r, 1]
    for q in PROTS:
        m = prot == q
        ax.scatter(ts[m, 0], ts[m, 1], s=6, alpha=0.5, color=COL[q], rasterized=True)
    ax.set_title("t-SNE coloured by protein", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    ax = axs[r, 2]
    sc = ax.scatter(ts[:, 0], ts[:, 1], s=6, c=yp, cmap="viridis", rasterized=True)
    plt.colorbar(sc, ax=ax, label="within-protein rscore percentile")
    ax.set_title("t-SNE coloured by rscore percentile", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    cors = {}
    for k in range(3):
        cors[f"PC{k + 1}"] = {q: float(spearmanr(P2[prot == q, k], yp[prot == q])[0]) for q in PROTS}
    out[key]["pc_spearman_with_rscore_pct"] = cors
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=11).fit(E)
    idx = nn.kneighbors(E, return_distance=False)[:, 1:]
    same = (prot[idx] == prot[:, None]).mean()
    out[key]["knn10_same_protein_frac"] = float(same)
    out[key]["knn10_same_protein_chance"] = float(sum(((prot == q).mean()) ** 2 for q in PROTS))
    nb = np.array([yp[idx[i]].mean() for i in range(len(yp))])
    out[key]["knn10_neighbour_mean_pct_vs_own_spearman"] = float(spearmanr(nb, yp)[0])
    out[key]["knn10_same_protein_neighbour_spearman_within"] = {}
    for q in PROTS:
        m = prot == q
        out[key]["knn10_same_protein_neighbour_spearman_within"][q] = float(spearmanr(nb[m], yp[m])[0])
fig.suptitle("GNN embeddings of split-B validation rows (seed 42, n=%d)" % len(y), fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "embedding_gnn.png")
plt.close(fig)
json.dump(out, open(RES / "embedding_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
