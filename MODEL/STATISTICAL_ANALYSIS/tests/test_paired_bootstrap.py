import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import paired_bootstrap as pb


def make_population(n_groups, per_group, rng, noise_a, noise_b):
    g = np.repeat(np.arange(n_groups), per_group)
    protein = np.array(["P1", "P2", "P3"])[rng.integers(0, 3, len(g))]
    gshift = rng.normal(0, 0.5, n_groups)[g]
    signal = rng.normal(0, 1, len(g)) + gshift
    y = signal * 10 + rng.normal(0, 3, len(g))
    pa = signal + rng.normal(0, noise_a, len(g))
    pb_ = signal + rng.normal(0, noise_b, len(g))
    return y, protein, g.astype(str), pa, pb_


def pop_macro(y, protein, p):
    return np.mean([spearmanr(y[protein == k], p[protein == k])[0] for k in np.unique(protein)])


def test_weighted_spearman_matches_scipy_on_explicit_resample():
    rng = np.random.default_rng(1)
    y, protein, groups, pa, _ = make_population(60, 4, rng, 0.8, 0.8)
    y = np.round(y)
    pa = np.round(pa, 1)
    ug, gcode = np.unique(groups, return_inverse=True)
    counts = pb.draw_counts(len(ug), 5, 7)
    W = counts[:, gcode].astype(float)
    ry = pb.wranks(W, y)
    rho = pb.wpearson(W, pb.wranks(W, pa), ry)
    for b in range(5):
        pick = np.repeat(np.arange(len(ug)), counts[b])
        idx = np.concatenate([np.where(gcode == j)[0] for j in pick])
        assert rho[b] == pytest.approx(spearmanr(y[idx], pa[idx])[0], abs=1e-9)


def test_ci_covers_true_difference():
    rng = np.random.default_rng(3)
    yp, protp, gp, pap, pbp = make_population(20000, 1, rng, 0.8, 1.6)
    true = pop_macro(yp, protp, pap) - pop_macro(yp, protp, pbp)
    assert true > 0.03
    rng = np.random.default_rng(11)
    y, prot, g, pa, pbv = make_population(900, 3, rng, 0.8, 1.6)
    long = pb.paired_analysis(y, prot, g, {"1": pa}, {"1": pbv}, n_boot=600, boot_seed=5, within_protein=False)
    r = long[(long["level"] == "ensemble") & (long["metric"] == "macro_spearman")].iloc[0]
    assert r["ci_lo"] <= true <= r["ci_hi"]
    assert not r["ci_includes_zero"]
    assert r["frac_A_gt_B"] > 0.99


def test_zero_difference_ci_includes_zero():
    rng = np.random.default_rng(5)
    y, prot, g, pa, pbv = make_population(900, 3, rng, 1.0, 1.0)
    long = pb.paired_analysis(y, prot, g, {"1": pa}, {"1": pbv}, n_boot=600, boot_seed=2, within_protein=False)
    r = long[(long["level"] == "ensemble") & (long["metric"] == "macro_spearman")].iloc[0]
    assert r["ci_includes_zero"]
    assert 0.05 < r["frac_A_gt_B"] < 0.95


def test_identical_models_exact_zero():
    rng = np.random.default_rng(8)
    y, prot, g, pa, _ = make_population(300, 3, rng, 1.0, 1.0)
    long = pb.paired_analysis(y, prot, g, {"1": pa, "2": pa + 0.0}, {"1": pa, "2": pa.copy()}, n_boot=300, boot_seed=1)
    sub = long[long["metric"].isin(["macro_spearman", "pooled_spearman", "pearson", "r2", "mae", "rmse"])]
    assert (sub["diff"] == 0).all()
    assert (sub["ci_lo"] == 0).all() and (sub["ci_hi"] == 0).all()
    assert sub["ci_includes_zero"].all()


def test_same_draws_for_both_models():
    rng = np.random.default_rng(9)
    y, prot, g, pa, pbv = make_population(200, 3, rng, 0.8, 1.2)
    l1 = pb.paired_analysis(y, prot, g, {"1": pa}, {"1": pbv}, n_boot=200, boot_seed=4, within_protein=False)
    l2 = pb.paired_analysis(y, prot, g, {"1": pbv}, {"1": pa}, n_boot=200, boot_seed=4, within_protein=False)
    a = l1[(l1["level"] == "ensemble") & (l1["metric"] == "pooled_spearman")].iloc[0]
    b = l2[(l2["level"] == "ensemble") & (l2["metric"] == "pooled_spearman")].iloc[0]
    assert a["ci_lo"] == pytest.approx(-b["ci_hi"], abs=1e-12)
    assert a["ci_hi"] == pytest.approx(-b["ci_lo"], abs=1e-12)


def test_seed_levels_and_summary():
    rng = np.random.default_rng(12)
    y, prot, g, pa, pbv = make_population(300, 3, rng, 0.8, 1.4)
    A = {s: pa + rng.normal(0, 0.2, len(pa)) for s in ["42", "123", "2026"]}
    B = {s: pbv + rng.normal(0, 0.2, len(pa)) for s in ["42", "123", "2026"]}
    long = pb.paired_analysis(y, prot, g, A, B, n_boot=200, boot_seed=1, within_protein=True)
    summ = pb.seed_summary(long)
    r = summ[summ["metric"] == "macro_spearman"].iloc[0]
    assert r["n_seed_pairs"] == 3 and r["n_seeds_diff_positive"] == 3
    assert r["diff_ens"] > r["seed_diff_mean"] - 0.05
    assert "within_P1_spearman" in set(long["metric"])


def test_rank_only_masks_scale_metrics():
    rng = np.random.default_rng(13)
    y, prot, g, pa, pbv = make_population(100, 3, rng, 0.8, 1.2)
    long = pb.paired_analysis(y, prot, g, {"1": pa}, {"1": pbv}, n_boot=50, boot_seed=1, rank_only_a=True, within_protein=False)
    r = long[(long["level"] == "ensemble") & (long["metric"] == "rmse")].iloc[0]
    assert np.isnan(r["diff"])
    r = long[(long["level"] == "ensemble") & (long["metric"] == "macro_spearman")].iloc[0]
    assert not np.isnan(r["diff"])
