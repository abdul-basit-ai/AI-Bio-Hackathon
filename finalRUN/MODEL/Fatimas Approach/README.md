# Fatima's approach: M3 RNA-protein model (side experiment)

Self-contained re-implementation of the "M3 | RNA-protein model" diagram (WhatsApp image in this folder) on frozen cached embeddings. Validation only; test partitions and labels were never read. No rows were added to the main registry.

Files
- build_cache.py: builds cache/ (ESM-2 residue embeddings; Omni RNA-token slices for blocks 4/8/11 from MODEL/OMNI/cache; nucleotide-to-token map; context-averaged Omni protein tokens).
- model.py: M3 network. train.py: training and evaluation of one run (appends to results/results.csv, writes results/<tag>.json, results/preds/<tag>.npz, checkpoints/<tag>.pt). evaluate.py: recomputes metrics from saved predictions, writes results/all_runs_table.csv, results/proxy_summary.csv and figures/.
- run_tune.sh, run_tune2.sh, run_screen.sh, run_seeds.sh, run_final.sh: the exact command batches that were run, in this order.

Reproduce (python = /home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python, run from this folder, 1 CPU thread, GPU about 3 GB)
```
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
$PY build_cache.py omni
$PY build_cache.py esm facebook/esm2_t33_650M_UR50D
$PY train.py --tag B_b8_esm_s42                      # M3 faithful, Omni block 8 RNA tokens + ESM-2
$PY train.py --tag B_b11_esm_s42 --block 11          # neighbouring layer
$PY train.py --tag B_b8_omniprot_s42 --prot omni     # Omni protein tokens instead of ESM-2
$PY train.py --tag B_b8_nocross_s42 --cross 0        # ablations: --bio 0, --struct 0, --useprot 0 [--pidemb 1]
$PY train.py --tag Bproxy_PP7_b11_esm_s42 --held PP7 --block 11   # unseen-protein proxy
$PY train.py --tag D_PP7_b11_esm_s42 --split D_PP7 --block 11     # other protocols
$PY evaluate.py
```
Or run the batch scripts in order. Runs take 20-60 s each.
