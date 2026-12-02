"""Build and execute notebooks/exploration.ipynb (all outputs embedded). usage: 30_build_notebook.py"""
import os, sys, nbformat as nbf
from nbclient import NotebookClient
ROOT = os.path.join(os.path.dirname(__file__), "..")
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md("""# A51 hackathon: exploring the assay and the outside-information study
Plain-language tour. Every number comes from files in this folder (`data/assay`, `results/`). Run `scripts/30_build_notebook.py` to rebuild.
**Question:** can outside information (public protein-RNA structures, folding physics, RNA language-model features) improve prediction of
`rscore` (how strongly a coat protein represses a reporter) for hairpins and proteins unlike the training data?""")
code("""import os, sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT = os.path.abspath(os.path.join(os.getcwd(), '..')) if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import fig_style as S; S.setup()
from a51ood import assay
df = assay.load_table(os.path.join(ROOT, 'data'))
print(len(df), 'measurements,', df.aptamer_id.nunique(), 'hairpins,', df.protein.nunique(), 'proteins')
df.groupby('protein').agg(rows=('y','size'), binder_rate=('binder','mean'), median_rscore=('rscore','median'), below_minus20=('rscore', lambda x: (x < -20).mean())).round(3)""")
md("## 1. The label: most hairpins do not bind, and the left tail is long")
code("""fig, axes = plt.subplots(1, 3, figsize=(11, 2.8), sharey=True)
for ax, p, c in zip(axes, assay.PROTEINS, [S.BLUE, S.ORANGE, S.AQUA]):
    y = df.rscore[df.protein == p].clip(-60, 45)
    ax.hist(y, bins=np.arange(-60, 46, 2), color=c, lw=0); ax.axvline(3.5, color=S.INK2, lw=1); ax.set_title(p); ax.set_xlabel('rscore (clipped to [-60, 45] for display)')
axes[0].set_ylabel('measurements'); plt.tight_layout(); plt.show()""")
md("""## 2. Design classes: the organisers' mutation logics
Each hairpin belongs to a design class (single-site changes, stem changes, combinatorial changes ...). Holding out whole classes is one of our out-of-distribution tests.""")
code("""t = df.drop_duplicates('aptamer_id').design_class.value_counts().head(15)
ax = t[::-1].plot.barh(color=S.BLUE, figsize=(6, 4.5)); ax.set_xlabel('hairpins'); plt.tight_layout(); plt.show()""")
md("""## 3. Being close to the wild-type site does not predict binding
The simplest 'outside' rule (smaller edit distance to the wild-type site = better) is useless across the library, although it helps among the very closest variants.""")
code("""from scipy.stats import spearmanr
col = {'PP7':'edit_dist_pp7','MS2':'edit_dist_ms2','Qb':'edit_dist_qb'}
fig, axes = plt.subplots(1, 3, figsize=(11, 2.9), sharey=True)
for ax, p, c in zip(axes, assay.PROTEINS, [S.BLUE, S.ORANGE, S.AQUA]):
    g = df[df.protein == p]; m = g.groupby(g[col[p]].clip(upper=12)).binder.mean()
    ax.plot(m.index, m.values, marker='o', ms=4, color=c, lw=1.5); ax.set_title(f'{p}  (Spearman, all rows: {spearmanr(-g[col[p]], g.rscore)[0]:+.2f})'); ax.set_xlabel('edits from the protein wild-type site (12 = 12 or more)')
axes[0].set_ylabel('share of binders'); plt.tight_layout(); plt.show()""")
md("## 4. How far is the test set from the training set in each regime? (edit distance to the nearest training hairpin)")
code("""import glob
d = {}
for reg, lab in [('random','random split (reference)'), ('newseq','A new sequence neighbourhoods'), ('newshape','B new design classes'), ('lopo_strict','D new protein and neighbourhoods')]:
    f = glob.glob(os.path.join(ROOT, 'results', 'oof_final', f'gbm_seq__{reg}.csv.gz'))
    if f: d[lab] = pd.read_csv(f[0]).mind
fig, ax = plt.subplots(figsize=(7, 3)); bins = np.arange(0, 16) - .5
for (lab, v), c in zip(d.items(), [S.GRAY, S.BLUE, S.ORANGE, S.VIOLET]):
    ax.hist(v.clip(upper=14), bins=bins, histtype='step', lw=1.8, color=c, label=lab, density=True)
ax.set_xlabel('edits to the nearest training hairpin (14 = 14 or more)'); ax.set_ylabel('share of test rows'); ax.legend(fontsize=8); plt.tight_layout(); plt.show()""")
nb.cells = C
if __name__ == "__main__":
    extra = os.path.join(ROOT, "scripts", "30_notebook_results.py")
    if os.path.exists(extra):
        exec(open(extra).read())
    nb.cells = C
    os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": os.path.join(ROOT, "notebooks")}}).execute()
    nbf.write(nb, os.path.join(ROOT, "notebooks", "exploration.ipynb")); print("saved notebooks/exploration.ipynb")
