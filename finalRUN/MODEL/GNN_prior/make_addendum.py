import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent
sys.path.insert(0, str(MODEL.parent))
from MODEL.COMMON import data as D

OUT = MODEL / "RESULTS" / "final_evaluation_manifest_gnn_prior_addendum.json"
SEEDS = [42, 123, 2026]
ID_SPLITS = ["A", "B", "E"]
AGN_SPLITS = ["C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb"]
TCOLS = ["tmpl_base_id_w", "tmpl_bb_kept_w", "tmpl_n_sub_base", "tmpl_n_del_base", "tmpl_strong_kept", "tmpl_strong_lost",
         "tmpl_n_insert", "tmpl_n_changed_span", "tmpl_pair_state_w", "tmpl_transversion_w", "tmpl_len_diff"]


def sha(p):
    return D.file_sha(p)


def main():
    assert not OUT.exists()
    ck = {}
    params = {}
    for rname, splits in [("sage_big_rg_scal_prior", ID_SPLITS), ("agnostic_rg_unseen_pooled_prior", AGN_SPLITS)]:
        for sp in splits:
            for sd in SEEDS:
                p = HERE / "runs" / rname / f"{sp}_seed{sd}" / "best.pt"
                assert p.exists()
                ck[f"{rname}/{sp}_seed{sd}"] = {"path": str(p.relative_to(MODEL.parent)), "sha256": sha(p)}
                params[f"{rname}/{sp}_seed{sd}"] = json.load(open(p.parent / "results" / "metrics.json"))["trainable_params"]
    code = {}
    for f in ["core.py", "models_gnn.py", "models_hybrid.py", "configs.py", "sweep.py", "export.py", "predict_split.py", "compute_metrics.py", "compare_v1.py",
              "protein_agnostic_cd/agnostic_cd.py", "protein_agnostic_cd/predict_rows.py", "data/template_features_aligned.csv", "VERSION.md"]:
        code[f] = sha(HERE / f)
    j = {
        "locked": True,
        "version": "addendum-1",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "extends": {"file": "MODEL/RESULTS/final_evaluation_manifest.json", "sha256": sha(MODEL / "RESULTS" / "final_evaluation_manifest.json"), "note": "the original locked manifest is not edited"},
        "statement": ("GNN_prior (v2-prior) was added AFTER the original test evaluation had been observed for the v1 baseline. It is a post-hoc addition with pre-registered, unselected features "
                      "(all 11, no selection, no tuning, rules in MODEL/GNN_prior/VERSION.md written before any result was seen). This limits how far its test numbers can be called an independent confirmation. "
                      "Written before any GNN_prior test prediction was produced. No model, transform, hyperparameter, checkpoint or ensemble weight may change in response to test results. Validation was used only for early stopping and a sanity check."),
        "label": "GNN_prior (v2-prior)",
        "baseline_label": "sage_big_rg_scal (v1)",
        "registry_family": "GNN_PRIOR",
        "exp_ids": {"id_form": "GNN_PRIOR_gnn_prior_sage_big_rg_scal_prior", "agnostic_form": "GNN_PRIOR_gnn_prior_agnostic_rg_unseen_pooled_prior"},
        "architecture": {
            "id_form": "dense GraphSAGE (self + mean of neighbours) on the RNA graph (backbone + base-pair edges), hidden 128, 4 residual blocks with LayerNorm and GELU, dropout 0.2, mean pooling, 16-d protein-id embedding after pooling, head MLP 256; row scalars 16 (5 baseline + 11 template)",
            "agnostic_form": "relational (rel) GNN layers as in the baseline agnostic_rg_unseen_pooled, hidden 128, 4 blocks, dropout 0.2, mean pooling, NO protein-id embedding, head MLP 256; row scalars 16",
            "head_init": "first head layer drawn as in v1, 11 input columns appended",
            "splits_id_form": ID_SPLITS, "splits_agnostic_form": AGN_SPLITS,
        },
        "hyperparameters": {"lr": 2e-3, "weight_decay": 1e-2, "batch_size": 128, "max_epochs": 60, "patience": 12, "early_stopping_metric": "validation macro Spearman", "loss": "Huber delta 1.0",
                            "scheduler": "OneCycle (pct_start 0.1)", "grad_clip": 1.0},
        "seeds": SEEDS,
        "features": {"tmpl_columns": TCOLS, "baseline_scalars": ["mfe", "edit_dist_pp7", "edit_dist_ms2", "edit_dist_qb", "edit_dist_own_wt"],
                     "source": "MODEL/GNN_prior/data/template_features_aligned.csv (own recomputation of the third-party script, equal to the friend CSV on 25,062 rows, supplies the 25,063rd)",
                     "standardisation_rule": "global z-score over the TRAIN rows of the split (all proteins pooled), per column, (x - mean) / (std + 1e-6); same code line as the 5 scalars; val and test use train statistics; not per protein; no selection of features"},
        "target_transform": {"id_form": "per-protein rank-gauss from train rows only; predictions mapped back to rscore through train quantiles",
                             "agnostic_form": "rg_unseen_pooled: per-protein rank-gauss on the two training proteins, pooled train quantiles for a protein without train rows (the held-out protein); back-mapping with train-only statistics"},
        "ensemble": {"definition": "3-seed mean prediction (seeds 42, 123, 2026), equal weights, on the rscore scale; file token 'ens'", "weights": "equal, not fitted"},
        "metrics": ["macro_per_protein_spearman (primary)", "pooled_spearman", "pearson", "r2", "mae", "rmse", "n_test_measurements", "n_unique_test_rna_sites (unique sequence_id)", "per_protein_metrics", "trainable_parameters"],
        "metric_notes": "C and D test contain only the held-out protein: rank metrics within that protein are primary; MAE, RMSE, R2 are calibration-dependent. y_pred on the rscore scale via train-only statistics.",
        "comparison": {"baseline_predictions": "MODEL/FINAL_EVALUATION/predictions/gnn_sage_big_rg_scal (A,B,E) and gnn_agnostic_rg_unseen_pooled (C,D) (read only)",
                       "tool": "MODEL/STATISTICAL_ANALYSIS/paired_bootstrap.py", "groups": "cluster_id (sequence_id as sensitivity)", "n_boot": 2000, "boot_seed": 0,
                       "verdict_rule": "supported: seed-averaged CI excludes zero and all seed differences have the same sign; suggestive: CI excludes zero, seeds disagree; not supported: CI includes zero",
                       "n_comparison_units_primary": 9},
        "split_manifest_sha256": {f"manifests/{v}": sha(D.MANIFESTS / v) for v in D.PROTOCOLS.values()},
        "interactions_sha256": sha(D.RAW / "interactions.csv"),
        "checkpoints": ck,
        "trainable_params": params,
        "code_sha256": code,
    }
    json.dump(j, open(OUT, "w"), indent=1)
    print(OUT)


if __name__ == "__main__":
    main()
