"""Tests for portfolio_cpcv: allocation suite, leak-free CPCV, PBO, DSR, benchmark."""

from __future__ import annotations

import ast
from pathlib import Path
import math

import numpy as np
import pytest

from quant_finance_lab import portfolio_cpcv as mod


def test_no_scipy_import() -> None:
    src_path = Path(mod.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "scipy" not in imported


def test_ledoit_wolf_cov_properties_and_high_dim() -> None:
    rng = np.random.default_rng(0)
    # Small-T, high-N regime: sample covariance is singular, LW must be SPD
    x = rng.normal(0.0, 0.02, size=(12, 20))
    cov_s = mod.sample_cov(x)
    cov_lw, delta = mod.ledoit_wolf_cov(x)

    assert cov_lw.shape == (20, 20)
    assert np.allclose(cov_lw, cov_lw.T, atol=1e-14)
    assert 0.0 < delta <= 1.0
    assert np.min(np.linalg.eigvalsh(cov_s)) <= 1e-12
    assert np.min(np.linalg.eigvalsh(cov_lw)) > 1e-8

    # Edge case: all zeros returns scaled zero target with shrinkage 1.0
    zeros_cov, zeros_delta = mod.ledoit_wolf_cov(np.zeros((10, 4)))
    assert zeros_delta == 1.0
    assert np.allclose(zeros_cov, 0.0)


def test_ledoit_wolf_isotropic_high_shrinkage() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 1.0, size=(30, 15))
    _, delta = mod.ledoit_wolf_cov(x)
    # True covariance is exact identity -> LW shrinkage should be substantial
    assert delta > 0.35


def test_min_variance_unconstrained_and_long_only_kkt() -> None:
    cov = np.array(
        [
            [0.04, 0.015, -0.005, 0.002],
            [0.015, 0.09, 0.01, 0.008],
            [-0.005, 0.01, 0.025, 0.004],
            [0.002, 0.008, 0.004, 0.06],
        ]
    )
    w_unc = mod.min_variance_weights(cov, long_only=False, ridge=0.0)
    ones = np.ones(4)
    exact_gmv = np.linalg.solve(cov, ones) / float(ones @ np.linalg.solve(cov, ones))
    assert np.allclose(w_unc, exact_gmv, atol=1e-12)

    w_lo = mod.min_variance_weights(cov, long_only=True, ridge=0.0)
    assert np.all(w_lo >= -1e-12)
    assert math.isclose(float(np.sum(w_lo)), 1.0, abs_tol=1e-12)

    # KKT conditions on the simplex
    g = cov @ w_lo
    lam = float(w_lo @ g)
    pos = w_lo > 1e-10
    assert np.allclose(g[pos], lam, atol=1e-8)
    assert np.all(g[~pos] >= lam - 1e-8)

    # Variance ordering: unconstrained <= long-only <= {EW, RP, HRP}
    v_unc = mod.portfolio_variance(w_unc, cov)
    v_lo = mod.portfolio_variance(w_lo, cov)
    v_ew = mod.portfolio_variance(mod.equal_weight(4), cov)
    v_rp = mod.portfolio_variance(mod.risk_parity_weights(cov), cov)
    v_hrp = mod.portfolio_variance(mod.hierarchical_risk_parity_weights(cov), cov)
    assert v_unc <= v_lo + 1e-12
    assert v_lo <= v_ew + 1e-12
    assert v_lo <= v_rp + 1e-12
    assert v_lo <= v_hrp + 1e-12


def test_risk_parity_erc_custom_budget_and_diagonal() -> None:
    cov = np.array(
        [
            [0.04, 0.018, 0.004, -0.003],
            [0.018, 0.06, 0.010, 0.002],
            [0.004, 0.010, 0.02, 0.005],
            [-0.003, 0.002, 0.005, 0.09],
        ]
    )
    w_erc = mod.risk_parity_weights(cov)
    assert np.all(w_erc > 0.0)
    assert math.isclose(float(np.sum(w_erc)), 1.0, abs_tol=1e-12)
    rc = mod.risk_contributions(w_erc, cov)
    assert np.allclose(rc, 0.25, atol=1e-9)

    # Scale invariance
    w_scaled = mod.risk_parity_weights(cov * 100.0)
    assert np.allclose(w_erc, w_scaled, atol=1e-10)

    # Custom risk budgets
    budget = np.array([0.5, 0.25, 0.15, 0.10])
    w_bud = mod.risk_parity_weights(cov, budgets=budget)
    rc_bud = mod.risk_contributions(w_bud, cov)
    assert np.allclose(rc_bud, budget, atol=1e-9)

    # Diagonal covariance recovers exact inverse-volatility weights
    stds = np.array([0.1, 0.2, 0.4, 0.5])
    diag_cov = np.diag(stds**2)
    w_diag = mod.risk_parity_weights(diag_cov)
    expected = (1.0 / stds) / np.sum(1.0 / stds)
    assert np.allclose(w_diag, expected, atol=1e-9)


def test_single_linkage_and_quasi_diag_exact() -> None:
    dist = np.array(
        [
            [0.0, 0.1, 0.8, 0.9],
            [0.1, 0.0, 0.7, 0.85],
            [0.8, 0.7, 0.0, 0.2],
            [0.9, 0.85, 0.2, 0.0],
        ]
    )
    linkage = mod.single_linkage_clustering(dist)
    expected = np.array(
        [
            [0.0, 1.0, 0.1, 2.0],
            [2.0, 3.0, 0.2, 2.0],
            [4.0, 5.0, 0.7, 4.0],
        ]
    )
    assert np.allclose(linkage, expected)
    assert mod.quasi_diagonalize(linkage, 4) == [0, 1, 2, 3]


def test_hrp_cluster_deduplication_and_edge_cases() -> None:
    # Assets 0 and 1 are nearly identical copies (corr=0.99); asset 2 is independent
    corr = np.array(
        [
            [1.0, 0.99, 0.0],
            [0.99, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    w_hrp = mod.hierarchical_risk_parity_weights(corr)
    assert np.all(w_hrp > 0.0)
    assert math.isclose(float(np.sum(w_hrp)), 1.0, abs_tol=1e-12)
    # HRP splits pair {0,1} vs {2}, preventing double-counting the duplicated asset
    assert w_hrp[2] > 0.45
    assert math.isclose(float(w_hrp[0] + w_hrp[1]), 1.0 - float(w_hrp[2]), abs_tol=1e-12)

    # N = 2 matches exact inverse-variance weights
    cov2 = np.array([[0.04, 0.01], [0.01, 0.16]])
    w2 = mod.hierarchical_risk_parity_weights(cov2)
    ivp2 = np.array([1.0 / 0.04, 1.0 / 0.16])
    ivp2 /= np.sum(ivp2)
    assert np.allclose(w2, ivp2, atol=1e-12)

    # N = 1
    assert np.allclose(mod.hierarchical_risk_parity_weights(np.array([[0.05]])), [1.0])


def test_allocate_portfolio_dispatcher() -> None:
    rng = np.random.default_rng(3)
    rets = rng.normal(0.0, 0.01, size=(15, 25))
    for method in ("equal_weight", "min_variance", "risk_parity", "hrp"):
        w = mod.allocate_portfolio(rets, method=method, use_shrinkage=True)
        assert w.shape == (25,)
        assert np.all(w >= 0.0)
        assert math.isclose(float(np.sum(w)), 1.0, abs_tol=1e-12)

    with pytest.raises(ValueError):
        mod.allocate_portfolio(rets, method="unknown")


def test_purged_kfold_and_cpcv_zero_leakage() -> None:
    n_samples = 240
    horizon = 6
    embargo = 4
    label_ends = np.minimum(np.arange(n_samples) + horizon - 1, n_samples - 1)

    # Confirm naive K-Fold leaks overlapping labels
    naive_groups = np.array_split(np.arange(n_samples), 5)
    naive_leaks = sum(
        mod.count_label_overlaps(np.setdiff1d(np.arange(n_samples), g), g, label_ends, embargo_steps=0)
        for g in naive_groups
    )
    assert naive_leaks > 0

    # Purged K-Fold + Embargo has ZERO overlap/embargo leakage
    pkf = mod.purged_kfold_splits(n_samples, n_splits=5, label_ends=label_ends, embargo_steps=embargo)
    assert len(pkf) == 5
    covered = np.sort(np.concatenate([te for _, te in pkf]))
    assert np.array_equal(covered, np.arange(n_samples))
    for tr, te in pkf:
        assert np.intersect1d(tr, te).size == 0
        assert mod.count_label_overlaps(tr, te, label_ends, embargo_steps=embargo) == 0

    # CPCV (N=6, k=2) -> 15 splits, 5 full backtest paths, ZERO leakage
    cpcv = mod.cpcv_splits(n_samples, n_groups=6, n_test_groups=2, label_ends=label_ends, embargo_steps=embargo)
    assert len(cpcv) == 15
    assert mod.cpcv_num_paths(6, 2) == 5
    for s in cpcv:
        assert np.intersect1d(s.train_idx, s.test_idx).size == 0
        assert mod.count_label_overlaps(s.train_idx, s.test_idx, label_ends, embargo_steps=embargo) == 0

    # Non-adjacent test groups {0, 4} must NOT purge interior middle indices
    split_04 = next(s for s in cpcv if s.test_groups == (0, 4))
    assert np.any((split_04.train_idx > 60) & (split_04.train_idx < 140))

    # Variable non-monotonic label ends still yield ZERO overlap leakage
    rng = np.random.default_rng(11)
    rand_h = rng.integers(0, 10, size=n_samples)
    var_ends = np.minimum(np.arange(n_samples) + rand_h, n_samples - 1)
    for s in mod.cpcv_splits(n_samples, n_groups=6, n_test_groups=2, label_ends=var_ends, embargo_steps=3):
        assert mod.count_label_overlaps(s.train_idx, s.test_idx, var_ends, embargo_steps=3) == 0

    # Reconstruct 5 complete paths of length n_samples
    returns = rng.normal(0.0, 0.01, size=n_samples)
    group_oos = {
        (s.split_id, g): returns[idx]
        for s in cpcv
        for g, idx in s.test_group_indices.items()
    }
    paths = mod.cpcv_backtest_paths(6, 2, cpcv, group_oos)
    assert paths.shape == (5, n_samples)
    for p in range(5):
        assert np.allclose(paths[p], returns)


def test_purged_cv_input_validation() -> None:
    with pytest.raises(ValueError):
        mod.purged_kfold_splits(50, n_splits=1)
    with pytest.raises(ValueError):
        mod.purged_kfold_splits(50, n_splits=5, embargo_steps=-1)
    bad_ends = np.arange(50)
    bad_ends[10] = 5
    with pytest.raises(ValueError):
        mod.purged_kfold_splits(50, n_splits=5, label_ends=bad_ends)
    with pytest.raises(ValueError):
        mod.cpcv_splits(50, n_groups=5, n_test_groups=5)


def test_pbo_planted_vs_noise_vs_ties() -> None:
    rng = np.random.default_rng(21)
    # 1. Identical tied columns -> omega=0.5, logit=0, pbo=0
    col = rng.normal(0.0, 0.01, size=(200, 1))
    tied = np.repeat(col, 5, axis=1)
    res_tied = mod.probability_of_backtest_overfitting(tied, n_partitions=6)
    assert res_tied.n_combinations == 20
    assert np.allclose(res_tied.omega, 0.5)
    assert np.allclose(res_tied.logits, 0.0)
    assert res_tied.pbo == 0.0

    # 2. Dominant true-alpha strategy among 19 noise strategies -> very low PBO
    noise = rng.normal(0.0, 0.01, size=(400, 19))
    winner = rng.normal(0.004, 0.01, size=(400, 1))
    res_dom = mod.probability_of_backtest_overfitting(np.hstack([winner, noise]), n_partitions=8)
    assert res_dom.n_combinations == 70
    assert res_dom.pbo < 0.05

    # 3. Pure random noise matrix -> PBO centered near 0.50
    pure_noise = rng.normal(0.0, 0.01, size=(600, 24))
    res_noise = mod.probability_of_backtest_overfitting(pure_noise, n_partitions=8)
    assert 0.20 <= res_noise.pbo <= 0.80

    with pytest.raises(ValueError):
        mod.probability_of_backtest_overfitting(pure_noise, n_partitions=7)
    with pytest.raises(ValueError):
        mod.probability_of_backtest_overfitting(col, n_partitions=4)


def test_psr_dsr_and_norm_ppf() -> None:
    # Acklam ppf round-trip accuracy
    for p in (1e-4, 0.001, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999, 1.0 - 1e-4):
        assert abs(mod._std_norm_cdf(mod._std_norm_ppf(p)) - p) < 1e-8

    # PSR at benchmark == obs is exactly 0.5
    assert math.isclose(
        mod.probabilistic_sharpe_ratio_from_stats(sr_obs=0.1, n_obs=250, sr_benchmark=0.1),
        0.5,
        abs_tol=1e-12,
    )

    # Negative skew and fat tails strictly reduce PSR for positive SR
    psr_norm = mod.probabilistic_sharpe_ratio_from_stats(0.12, 252, skewness=0.0, kurtosis=3.0)
    psr_skew = mod.probabilistic_sharpe_ratio_from_stats(0.12, 252, skewness=-1.5, kurtosis=3.0)
    psr_fat = mod.probabilistic_sharpe_ratio_from_stats(0.12, 252, skewness=0.0, kurtosis=10.0)
    assert psr_skew < psr_norm
    assert psr_fat < psr_norm

    # Expected max Sharpe monotonicity and DSR == PSR(0) for single trial
    assert mod.expected_max_sharpe(0.05, 1) == 0.0
    sr10 = mod.expected_max_sharpe(0.05, 10)
    sr100 = mod.expected_max_sharpe(0.05, 100)
    assert 0.0 < sr10 < sr100

    dsr_1 = mod.deflated_sharpe_ratio_from_stats(0.10, 500, 0.0, 3.0, 0.05, n_trials=1)
    psr_0 = mod.probabilistic_sharpe_ratio_from_stats(0.10, 500, 0.0, 3.0, sr_benchmark=0.0)
    assert math.isclose(dsr_1, psr_0, abs_tol=1e-12)

    dsr_10 = mod.deflated_sharpe_ratio_from_stats(0.10, 500, 0.0, 3.0, 0.05, n_trials=10)
    dsr_100 = mod.deflated_sharpe_ratio_from_stats(0.10, 500, 0.0, 3.0, 0.05, n_trials=100)
    assert dsr_100 < dsr_10 < dsr_1

    # Zero-variance returns handled cleanly
    psr_zero = mod.probabilistic_sharpe_ratio(np.zeros(50))
    assert math.isclose(psr_zero.prob, 0.5, abs_tol=1e-12)


def test_random_walk_no_edge_and_run_benchmark_format() -> None:
    # Average across multiple seeds since a single ~3-year sample has SE(SR) ~ 0.57
    mom_srs = []
    ridge_srs = []
    rev_srs = []
    for seed in range(100, 112):
        ret_rw = mod.simulate_random_walk_data(n_samples=1200, n_assets=6, seed=seed)
        mkt_rw = np.mean(ret_rw, axis=1)
        feats_rw = mod._build_causal_features(mkt_rw)
        wf_rw = mod._walk_forward_eval(feats_rw, mkt_rw, horizon=5, embargo_steps=5)
        ridge_srs.append(wf_rw["ridge_signal"]["sharpe"])
        mom_srs.append(wf_rw["momentum_20d"]["sharpe"])
        rev_srs.append(wf_rw["mean_rev_5d"]["sharpe"])

    # On pure zero-drift random walks, mean OOS Sharpe across 12 seeds is near zero
    assert abs(float(np.mean(ridge_srs))) < 0.45
    assert abs(float(np.mean(mom_srs))) < 0.45
    assert abs(float(np.mean(rev_srs))) < 0.45

    report = mod.run_benchmark()
    assert isinstance(report, str)
    assert "synthetic simulation for research only" in report.lower()
    assert "financial advice" in report.lower()

    heading_lines = [line for line in report.splitlines() if line.startswith("#")]
    assert len(heading_lines) >= 4
    assert all(line.startswith("### ") for line in heading_lines)
