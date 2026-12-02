# executed inside 30_build_notebook.py: appends the results sections to the notebook cell list C (md / code helpers are in scope)
md("""## 5. Stage 1: the contact transformer, checked on structures it never saw
Our own frame-averaging transformer (4.7 M parameters) was pretrained on public protein-RNA complexes (clusters of ≥30% identical proteins never straddle
train/validation/test; the coat-protein homologs were removed from training). The question here is only: *does it know where proteins touch RNA?*""")
code("""import json
from IPython.display import Image, display
V = json.load(open(os.path.join(ROOT, 'results', 'contact_validation.json')))
rows = []
for m in ['random_init', 'no3d', 'noesm', 'main', 'main4']:
    for s in ['val', 'test', 'coat', 'dimers']:
        r = V[m][s]; rows.append(dict(model=m, set=s, AUROC=round(r['auroc'], 3), AUPRC=round(r['auprc'], 3), enrichment_over_chance=round(r['auprc'] / r['prevalence'], 1)))
pd.DataFrame(rows).pivot(index='model', columns='set', values='AUROC').loc[['random_init', 'no3d', 'noesm', 'main', 'main4']]""")
md("*random_init* = untrained network, *no3d* = same architecture with all coordinates removed, *noesm* = without protein language-model embeddings, *main4* = main plus base-contact / backbone-contact output heads.")
code("display(Image(os.path.join(ROOT, 'figures', 'fig2_contact_validation.png')))")
md("""## 6. Stage 2: does outside information help predict rscore on unseen data?
Each row is one model, evaluated on five split families that differ in *what the test data have never seen*. The figure shows (A) accuracy and (B) paired changes
against the model's own twin without the outside feature. Intervals come from a bootstrap over clusters of look-alike hairpins (or design classes), so they are not over-confident.""")
code("""M = pd.read_csv(os.path.join(ROOT, 'results', 'tables', 'metrics_seeds.csv')); M = M[(M.protein == 'macro') & (M.metric == 'spearman')]
t = M.pivot(index='model', columns='regime', values='est').round(3)[['newseq', 'newshape', 'lopo', 'lopo_strict']]; t""")
code("display(Image(os.path.join(ROOT, 'figures', 'fig3_ladder.png')))")
md("""**Reading panel B.** Only the *crystal template* (which wild-type nucleotides touch the protein in the public structure) helps consistently, most for new proteins.
Our contact model is not distinguishable from its controls; the untrained-network control even scores +0.02 on new neighbourhoods, which is more than any real contact feature.""")
md("## 7. Why the contact model does not transfer: it cannot see mutation effects at the contacting bases")
code("""mech = pd.read_csv(os.path.join(ROOT, 'results', 'tables', 'mechanism.csv'))
t = mech.pivot_table(index='feature', columns='max_edits', values='spearman', aggfunc='mean').round(3)
t.columns = [f'variants within {c} edit(s) of wild type' for c in t.columns]; t.sort_values(t.columns[0], ascending=False)""")
md("Among the closest variants of each wild-type site, the number of edits and the template identity track rscore; the contact model's predicted contact at the same nucleotides does not (it even points the wrong way).")
md("## 8. End-to-end fine-tuning: does pretraining on PDB help?")
code("""F = pd.read_csv(os.path.join(ROOT, 'results', 'tables', 'metrics_finetune.csv')); F = F[(F.protein == 'macro') & (F.metric == 'spearman')]
d = pd.read_csv(os.path.join(ROOT, 'results', 'tables', 'deltas_finetune.csv')); d = d[(d.protein == 'macro') & (d.metric == 'spearman') & (d.a == 'ft_main') & (d.b == 'ft_scratch')]
print(F.pivot(index='model', columns='regime', values='est').round(3).to_string()); print(); print('pretrained minus scratch (paired):'); print(d[['regime', 'delta', 'lo', 'hi']].round(3).to_string(index=False))""")
md("""## 9. Design stretch: GNRPA search over hairpins
Fixed anatomy (stem/bulge/loop pattern of each protein's wild-type site), nucleotides chosen by nested rollout policy adaptation, objective = predicted specificity (target minus best other protein) minus a penalty
for any base pair the sequence's minimum-free-energy fold does not keep. Equal budget (3,000 evaluations) for best-of-N random sampling. The search model (A) is trained on one half of the library, the judge (B) on the disjoint half.""")
code("""D = pd.read_csv(os.path.join(ROOT, 'results', 'design', 'designs.csv'))
tp = os.path.join(ROOT, 'results', 'design_trust', 'designs.csv')
if os.path.exists(tp): D = pd.concat([D, pd.read_csv(tp)])
D.groupby(['target', 'method']).agg(valid=('valid', 'mean'), model_A=('score_A', 'mean'), judge_B=('B_spec', 'mean'), judge_B_sd=('B_spec', 'std'),
                                    edits_to_nearest_measured=('dist_to_library', 'mean'), edits_to_wild_type=('dist_to_wt', 'mean'), searches=('seed', 'count')).round(2)""")
code("display(Image(os.path.join(ROOT, 'figures', 'fig5_design.png')))")
md("""## 10. Take-aways
1. **Public structures help as a prior about *where* the protein reads the RNA, and the gain shows up when the protein is new** (+0.031 on a held-out protein, +0.021 with new neighbourhoods; about 0 when only the hairpins are new).
2. **A contact network trained on PDB complexes does learn real contact geometry** (AUROC 0.82 on the three assay dimers, which it never saw), **but frozen contact features do not improve rscore prediction**, and shuffled-structure / no-3D / untrained controls are as good.
3. **Pretraining helps end-to-end fine-tuning only on new sequence neighbourhoods (+0.04 over random init)**; on new design classes (+0.005) and new proteins (+0.002) it does not, and it never beats the Katz-style CNN.
4. **Averaging 4 seeds of the Katz-style CNN is worth +0.02 to +0.04** and is as strong as adding boosting; the best model adds the template on top.
5. **Design: optimising the surrogate does not transfer to an independent judge** unless the search is anchored by the crystal-template prior (MS2).""")
