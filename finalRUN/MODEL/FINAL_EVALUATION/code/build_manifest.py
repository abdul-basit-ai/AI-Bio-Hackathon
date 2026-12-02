import hashlib
import json
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from final_specs import *

OUT = MODEL / "RESULTS" / "final_evaluation_manifest.json"
assert not OUT.exists()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


reg = {}
for r in registry_rows():
    reg[(r["exp_id"], r["split"], r["seed"])] = r

models, hsel = resolved_models()
TL_REF = {}
for ex in ["B0_baseline", "B0_baseline_s123", "B0_baseline_s7", "X1_ext_affinity", "X1_ext_affinity_s123", "X1_ext_affinity_s7"]:
    m = json.load(open(MODEL / "TRANSFER_LEARNING" / ex / "results" / "metrics.json"))
    TL_REF[ex] = {k: round(m[k]["macro_spearman"], 4) for k in ["lightgbm", "extra_trees"]}


def ref_val(m, split, seed):
    k = m["kind"]
    if m["name"] == "extra_trees_rankgauss" and split == "B" and seed == 42:
        j = json.load(open(MODEL / "CLASSICAL_ML/target_transform/results_B.json"))
        return {"val_macro_spearman": round(j["extra_trees_rankgauss"]["macro_spearman"], 4), "source": "CLASSICAL_ML/target_transform/results_B.json"}
    if k == "tl":
        ex = {"TL_B0_baseline": "B0_baseline", "TL_X1_ext_affinity": "X1_ext_affinity"}[m["exp_id"]]
        ex = ex if seed == 42 else f"{ex}_s{seed}"
        return {"val_macro_spearman_by_learner": TL_REF[ex], "source": f"TRANSFER_LEARNING/{ex}/results/metrics.json"}
    eid = m["exp_id"]
    r = reg.get((eid, split, str(seed)))
    if r:
        return {"val_macro_spearman": float(r["val_macro_spearman"]), "val_spearman_pooled": float(r["val_spearman"]), "source": "experiment_registry.csv"}
    return None


def run_info(m, split, seed):
    d = {"split": split, "seed": seed, "registry_reference": ref_val(m, split, seed)}
    if m["kind"] in ("gnn", "dl", "gnn_agn"):
        rd = MODEL / m["path"] / f"{split}_seed{seed}"
        cks = sorted(rd.glob("best*.pt")) if rd.exists() else []
        if cks:
            d["mode"] = "checkpoint"
            d["checkpoints"] = [{"path": str(c.relative_to(ROOT)), "sha256": sha(c)} for c in cks]
            d["config_path"] = str((rd / "config.yaml").relative_to(ROOT))
            d["config_sha256"] = sha(rd / "config.yaml")
            cfg = yaml.safe_load(open(rd / "config.yaml"))
            d["hyperparameters"] = {"model": cfg["model"], "train": cfg["train"], "per_protein": cfg.get("per_protein", False), "feat": cfg.get("feat")}
        else:
            d["mode"] = "retrain"
            d["retrain_command"] = f"{PY} MODEL/FINAL_EVALUATION/code/run_gnn_family.py --model {m['name']} --split {split} --seed {seed}"
            d["retrain_recipe"] = f"configs.ALL group={m['group']} name={m['cfgname']}; train on partition train, early stop on val macro Spearman"
    else:
        d["mode"] = "retrain"
        d["retrain_command"] = f"{PY} MODEL/FINAL_EVALUATION/code/run_{ {'cls': 'classical', 'coral': 'coral', 'omni': 'omni', 'tl': 'tl'}[m['kind']] }.py --model {m['name']} --split {split} --seed {seed}"
    return d


HP = {
    "ridge_baseline": {"estimator": "sklearn Ridge(alpha=10.0)", "scaler": "StandardScaler fit on train rows", "target": "global z-score with train mean/sd (all train rows), inverse by train mean/sd"},
    "extra_trees_rankgauss": {"estimator": "ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5, n_jobs=2, random_state=seed)", "scaler": "StandardScaler fit on train rows", "target": "per-protein rank-gauss from train rows; inverse by per-protein train quantiles"},
    "extra_trees_agnostic_z": {"estimator": "ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5, n_jobs=2, random_state=seed)", "scaler": "StandardScaler fit on train rows", "target": "global z-score with train mean/sd; held-out protein one-hot column zeroed"},
    "coral_a4_rna4_cross0_rg": {"command_args": "--rna_blocks 4 --cross 0 --n_layers 1 --target rg (lr_pre 2e-5, lr_head 3e-4, wd 0.1, head_h 1024, head_dropout 0.6, epochs 12, patience 4, bs 64, huber)", "pretrained": "DNABERT-2 RNA encoder + CORAL cross layers, protein encoder frozen", "target": "per-protein rank-gauss from train rows, pooled train quantiles as fallback for a protein without train rows"},
    "omni_b10_z": {"head": "block10 first+protein-mean+RNA-mean pooling, MLP 256-64-1, p_in 0.1, p_h 0.1, wd 0.01, lr 3e-4, bs 128, epochs 60, patience 10, huber, wsum false", "features": "OMNI/cache/block10.npy standardised per dimension on train rows", "target": "global z with train mean/sd"},
    "omni_b10_rg": {"head": "same as omni_b10_z", "features": "OMNI/cache/block10.npy standardised per dimension on train rows", "target": "per-protein rank-gauss from train rows"},
    "tl_data_only": {"estimators": ["LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, random_state=seed)", "ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5, random_state=seed)"], "features": "build_features descriptors", "target": "per-protein rank-gauss from train rows; predictions mapped back to rscore scale by per-protein train quantiles", "sub_models_written": ["<name>_lightgbm", "<name>_extra_trees", "<name> (selected learner)"], "primary_learner_rule": "per run, the learner with the higher val macro Spearman of the retrained run (registry rule)"},
    "tl_ext_affinity": {"estimators": "same as tl_data_only", "features": "build_features descriptors + external MS2 affinity feature (strict removal of external sequences within 2 edits of any val or test RNA; 5-fold LGBM affinity model)", "target": "per-protein rank-gauss from train rows", "primary_learner_rule": "same as tl_data_only"},
}

FEATURES = {
    "cls": "one-hot sequence (27x4), k-mer 1-3 frequencies, 12 structure descriptors from dot-bracket, GC, mfe, 3 WT edit distances, own-WT distance, protein one-hot (held-out protein zeroed for C/D)",
    "gnn": "nucleotide graph (A/C/G/U node ids, position embedding, backbone edges, base-pair edges from supplied dot-bracket), protein-id embedding, row scalars if scalars=True (mfe, 3 WT distances, own-WT distance; standardised on train rows)",
    "dl": "one-hot sequence + dot-bracket ids through 1D CNN; protein conditioning per config",
    "gnn_agn": "nucleotide graph as GNN, five row scalars standardised on train rows, NO protein identity",
    "coral": "RNA sequence (DNABERT-2 tokens) and protein sequence tokens; no row scalars",
    "omni": "frozen OmniBinder-XL block-10 hidden states (first token, protein mean, RNA mean) of the protein+RNA sequence pair",
    "tl": "descriptors as cls (+ external affinity feature for tl_ext_affinity)",
}

man_models = {}
for m in models:
    e = {"label": m["label"], "role": m["role"], "kind": m["kind"], "architecture": m["label"], "experiment_id": m["exp_id"], "protocols_valid": m["protocols"],
         "input_features": FEATURES[m["kind"]]}
    if m["kind"] in ("gnn", "dl", "gnn_agn"):
        e["target_transformation"] = {"z": "global z-score from train rows", "rg": "per-protein rank-gauss from train rows only; inverse by per-protein train quantiles", "rg_unseen_pooled": "per-protein rank-gauss on training proteins; pooled train quantiles for a protein without train rows", "rg_global": "single pooled rank-gauss over all train rows"}
    e["hyperparameters"] = HP.get(m["name"], "see per-run hyperparameters")
    e["runs"] = [run_info(m, s, sd) for s, seeds in m["splits"].items() for sd in seeds]
    e["seeds_by_split"] = m["splits"]
    man_models[m["name"]] = e

man_ens = {}
for en in ENSEMBLES:
    man_ens[en["name"]] = {"label": en["label"], "role": en["role"], "splits": en["splits"], "members": [f"{mm}:seed{s}" for mm in en["members"] for s in en["seeds"]], "weights": "equal weights (1/n_members), arithmetic mean of members' rscore-scale predictions; no validation-fitted weights; members and architecture set selected on B validation (audit m4)", "available_splits_note": "4-architecture ensemble exists only on B because gat/gine/rel big_rg_scal checkpoints exist only on B; A and E have the sage recipe only"}

files = {}
for n in ["A_rna_site", "B_rna_neighbourhood", "C_lopo_MS2", "C_lopo_PP7", "C_lopo_Qb", "D_dual_cold_MS2", "D_dual_cold_PP7", "D_dual_cold_Qb", "E_wt_distance"]:
    files[f"manifests/{n}.csv"] = sha(ROOT / "Splitdata/v1/manifests" / f"{n}.csv")
files["sequence_table.csv"] = sha(ROOT / "Splitdata/v1/sequence_table.csv")
files["split_config.json"] = sha(ROOT / "Splitdata/v1/split_config.json")

man = {
    "locked": True,
    "version": 1,
    "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "statement": "Written before any test prediction was produced and before any test label was used by the evaluation code. No model, transform, hyperparameter, threshold, checkpoint choice or ensemble weight may change in response to test results.",
    "audit_verdict": "PASS WITH LIMITATIONS (MODEL/RESULTS/leakage_audit.md)",
    "split_manifest_sha256": files,
    "interactions_sha256": sha(ROOT / "rawdata/interactions.csv"),
    "metrics": ["macro_per_protein_spearman (primary)", "pooled_spearman", "pearson", "r2", "mae", "rmse", "n_test_measurements", "n_unique_test_rna_sites (unique sequence_id)", "per_protein_metrics", "trainable_parameters"],
    "metric_notes": "C and D test contain only the held-out protein: rank metrics within that protein are primary; MAE, RMSE, R2 are calibration-dependent. y_pred is on the original rscore scale via train-only statistics.",
    "protocols": {"A,B,E": "familiar proteins; id-embedding and per-protein models allowed", "C,D": "protein-agnostic models only; no id embedding, no per-protein head, no held-out-protein statistics"},
    "hybrid_variant_selection_val_only": hsel,
    "ensemble_rule": "equal-weight mean of members' rscore-scale predictions; weights not fitted",
    "retraining_rule": "train on partition train, early stop on partition val, same recipe and seed as registry; record val score and flag deviation > 0.02 macro Spearman versus the registry value",
    "models": man_models,
    "ensembles": man_ens,
    "code": {p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
}
OUT.write_text(json.dumps(man, indent=1))
print(OUT, len(man_models), sum(len(v["runs"]) for v in man_models.values()))
