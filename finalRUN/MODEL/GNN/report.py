import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from configs import ALL

MODEL = Path(__file__).resolve().parents[1]
PY = "/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python"
reg = pd.read_csv(MODEL / "RESULTS" / "experiment_registry.csv")

DESC = {
    "backbone_only": "RNA graph with backbone edges only (base-pair adjacency zeroed; identical features, identical parameter count to backbone_basepair).",
    "backbone_basepair": "RNA graph with backbone plus base-pair edges parsed from the supplied dot-bracket structure.",
    "backbone_structfeat": "Backbone edges (or backbone+base-pair) with an additional per-node paired/unpaired structure feature. Not capacity-matched to the main ablation; used to test whether the structure information can enter as a node feature instead of as edges.",
    "protein_conditioned": "Backbone+base-pair (and backbone-only counterparts) relational GNN with different protein conditioning schemes.",
    "cnn": "One-hot sequence CNN baselines.",
    "cnn_ss": "Sequence+structure (dot-bracket one-hot channels) residual CNN.",
    "transformer": "Small pre-norm Transformer encoder.",
    "gru": "Bidirectional GRU.",
    "multitask": "Shared encoder with per-protein heads (multihead) versus fully separate per-protein models.",
}


def run_readme(cfg, runs):
    fam = cfg["family"]
    base = MODEL / ("GNN" if fam == "GNN" else "DEEP_LEARNING") / cfg["group"] / cfg["name"]
    if cfg["group"] == "hybrid_omni_proxy":
        base = MODEL / "OMNI" / "hybrid_gnn" / "protein_holdout_proxy" / cfg["name"]
    elif cfg["group"].startswith("hybrid_"):
        base = MODEL / ("OMNI" if cfg["group"] == "hybrid_omni" else "CORAL") / "hybrid_gnn" / cfg["name"]
    lines = [f"# {cfg['group']}/{cfg['name']}", "", DESC.get(cfg["group"], ""), "", "Model config:", "", "```", yaml.safe_dump(cfg["model"], sort_keys=True).strip(), "```", "",
             f"Training: {json.dumps(cfg['train'])}; per_protein={cfg['per_protein']}", "",
             "| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |", "|---|---|---|---|---|---|---|---|"]
    for _, r in runs.sort_values(["split", "seed"]).iterrows():
        lines.append(f"| {r.split} | {r.seed} | {r.val_spearman} | {r.val_macro_spearman} | {r.val_pearson} | {r.val_rmse} | {r.trainable_params} | {r.train_seconds} |")
    lines += ["", "Reproduce (per split and seed):", "", "```", f"{PY} {MODEL}/GNN/sweep.py --name {cfg['name']} --split B --seed 42 --force", "```", "",
              "Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.", ""]
    (base / "README.md").write_text("\n".join(lines))


def group_readme(fam, group, cfgs):
    base = MODEL / ("GNN" if fam == "GNN" else "DEEP_LEARNING") / group
    if group.startswith("hybrid_"):
        return
    r = reg[(reg.family == fam) & (reg.status == "Completed") & reg.exp_id.str.startswith(f"{fam}_{group}_")]
    lines = [f"# {group}", "", DESC.get(group, ""), "", "Validation results (mean over available seeds; sd shown when more than one seed). Model selection and early stopping on val only; test untouched.", "",
             "| run | split | seeds | val spearman | val macro spearman | val pearson | val rmse |", "|---|---|---|---|---|---|---|"]
    for e, g in r.groupby("exp_id"):
        for sp, h in g.groupby("split"):
            def f(c):
                s = h[c]
                return f"{s.mean():.4f} +- {s.std():.4f}" if len(s) > 1 else f"{s.mean():.4f}"
            lines.append(f"| {e.split('_', 2)[2]} | {sp} | {len(h)} | {f('val_spearman')} | {f('val_macro_spearman')} | {f('val_pearson')} | {h.val_rmse.mean():.3f} |")
    lines += ["", "Shared code: `MODEL/GNN/core.py` (data, trainer, logging, archive), `MODEL/GNN/models_gnn.py`, `MODEL/DEEP_LEARNING/models_dl.py`, `MODEL/GNN/configs.py`, `MODEL/GNN/sweep.py`.", ""]
    (base / "README.md").write_text("\n".join(lines))


groups = {}
for cfg in ALL:
    fam = cfg["family"]
    rr = reg[(reg.exp_id == f"{fam}_{cfg['group']}_{cfg['name']}") & (reg.status == "Completed")]
    if len(rr):
        run_readme(cfg, rr)
        groups.setdefault((fam, cfg["group"]), []).append(cfg)
for (fam, g), cf in groups.items():
    group_readme(fam, g, cf)
