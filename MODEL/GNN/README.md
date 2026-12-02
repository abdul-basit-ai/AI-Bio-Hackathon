# RNA graph neural networks (family GNN)

Code (shared by GNN and DEEP_LEARNING experiments):

- `core.py`: graph/tensor construction, trainer (AdamW + OneCycle, Huber on train-standardised target, early stopping on val macro Spearman, seed control), metric/prediction/log writing, registry logging, S3 archive.
- `models_gnn.py`: dense padded-adjacency message passing in plain torch (GCN, GraphSAGE, GAT, GIN, relation-aware `rel`, GINE), residual blocks with LayerNorm, pooling (mean, sum, max, meanmax, attention), protein conditioning.
- `configs.py`: every experiment configuration. `sweep.py`: runner. `report.py`: regenerates the README tables. `analysis.py`: paired seed comparisons and seed ensembles. `summarize.py`: registry tables. `export.py`: pooled graph vectors.
- Experiment folders: `backbone_only/`, `backbone_basepair/`, `backbone_structfeat/`, `protein_conditioned/`. Each run lives in `<group>/<run>/<split>_seed<seed>/` with config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json (S3 URI), repro.sh and the checkpoint.

Graph: nodes are nucleotides (learned nucleotide embedding plus learned position embedding), backbone edges between neighbours, base-pair edges parsed from the supplied dot-bracket `structure`. Verified for all 25,063 rows: sequence and structure lengths match (14-27 nt) and brackets are balanced. The backbone-only and backbone+base-pair models share identical features and identical parameter counts; the base-pair adjacency is simply zeroed in the backbone-only variant.

Reproduce a run: `/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python MODEL/GNN/sweep.py --name <run name from configs.py> --split B --seed 42 --force` (add `--no_archive` to skip S3).

## Exporting pooled RNA-graph vectors for a CORAL/Omni + GNN hybrid

```python
import sys
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/GNN")
from export import pooled_vectors
v = pooled_vectors("/home/ec2-user/SageMaker/finalRUN/MODEL/GNN/protein_conditioned/rel_bbbp_id_head/B_seed42", row_ids=None)
```

Returns a float32 array `[len(row_ids), 64]` (all 25,063 rows when `row_ids=None`, row_id order as in `COMMON/data.load_table`). It is the pooled graph vector before the prediction head, taken from the best checkpoint. Caution: the checkpoint was trained on the train partition of its split only, so train-row vectors are in-sample and val/test-row vectors are out-of-sample. A hybrid must use the vector exported from the checkpoint of the same split it is evaluated on, and must not mix checkpoints across splits. Protein-conditioned checkpoints inject the protein embedding only after pooling (`cond_where=head`), so the exported vector itself is protein-agnostic; the node-conditioned variants bake the protein in.
