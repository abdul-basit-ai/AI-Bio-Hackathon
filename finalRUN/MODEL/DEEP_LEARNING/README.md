# From-scratch deep-learning baselines (family DEEP_LEARNING)

Models in `models_dl.py` (one-hot CNN with optional residual blocks, sequence+structure CNN where dot-bracket one-hot channels are added, small pre-norm Transformer, BiGRU). The trainer, configs, sweep runner and report scripts are shared with the GNN family in `MODEL/GNN/` (`core.py`, `configs.py`, `sweep.py`). Folders: `cnn/` (one-hot), `cnn_ss/` (sequence+structure), `transformer/`, `gru/`, `multitask/` (shared encoder with per-protein heads versus separate per-protein models). Per-run artifacts follow the same layout as GNN.

Protein handling: `cond=none` (agnostic), `id` (embedding concatenated before the head), `idhead` (per-protein output heads, i.e. the multi-task variant), `dist` (own-WT edit distance scalar), `per_protein=true` (three independent models). Per-protein heads or ids are only valid for familiar-protein splits (A, B, E).

Reproduce: `/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python MODEL/GNN/sweep.py --name <run> --split B --seed 42 --force`.
