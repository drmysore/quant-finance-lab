"""Tests for cointegration_pairs: Engle-Granger, OU MLE, Kalman hedge, causal backtest."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from quant_finance_lab import cointegration_pairs as mod


def test_no_scipy_or_torch_import() -> None:
    src_path = Path(mod.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "scipy" not in imported
    assert "torch" not in imported


def test_mackinnon_critical_values() -> None:
    c_100 = mod.mackinnon_critical_values(100, n_vars=2, regression="c")
    c_1000 = mod.mackinnon_critical_values(1000, n_vars=2, regression="c")
    assert c_100["1%"] < c_100["5%"] < c_100["10%"] < 0.0
    # Finite-sample critical values are strictly more negative than large-sample values.
    assert c_100["5%"] < c_1000["5%"]
    assert math.isclose(c_1000["5%"], -3.3377 - 5.967 / 1000.0 - 8.98 / 1e6, rel_tol=1e-12)

    adf_c = mod.mackinnon_critical_values(500, n_vars=1, regression="c")
    # Engle-Granger N=2 critical values are more negative than univariate ADF N=1.
    eg_c = mod.mackinnon_critical_values(500, n_vars=2, regression="c")
    assert eg_c["5%"] < adf_c["5%"]

    ct_c = mod.mackinnon_critical_values(500, n_vars=2, regression="ct")
    assert ct_c["5%"] < eg_c["5%"]

    with pytest.raises(ValueError):
        mod.mackinnon_critical_values(5, n_vars=2, regression="c")
    with pytest.raises(ValueError):
        mod.mackinnon_critical_values(100, n_vars=3, regression="c")
    with pytest.raises(ValueError):
        mod.mackinnon_critical_values(100, n_vars=2, regression="n")


def test_adf_fixed_matches_manual_ols_and_distinguishes_unit_root() -> None:
    ou = mod.simulate_ou_process(600, theta=0.15, mu=0.0, sigma=0.05, dt=1.0, seed=7)
    res_ou = mod.adf_test(ou, max_lags=2, regression="c", ic="fixed", n_vars=1)

    # Independently recompute the exact ADF regression via numpy OLS.
    dy = np.diff(ou)
    row_start = 2
    target = dy[row_start:]
    m = target.size
    design = np.column_stack(
        [
            ou[:-1][row_start:],
            np.ones(m),
            dy[row_start - 1 : row_start - 1 + m],
            dy[row_start - 2 : row_start - 2 + m],
        ]
    )
    beta, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ beta
    s2 = float(np.dot(resid, resid)) / (m - design.shape[1])
    se0 = math.sqrt(s2 * float(np.linalg.inv(design.T @ design)[0, 0]))
    t_manual = float(beta[0]) / se0

    assert res_ou.used_lag == 2
    assert math.isclose(res_ou.t_stat, t_manual, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(res_ou.gamma, float(beta[0]), rel_tol=1e-11, abs_tol=1e-11)
    assert res_ou.reject_1pct

    # Pure Gaussian random walk should fail to reject unit root.
    rng = np.random.default_rng(11)
    rw = np.cumsum(rng.normal(0.0, 1.0, size=600))
    res_rw = mod.adf_test(rw, regression="c", ic="aic", n_vars=1)
    assert not res_rw.reject_5pct
    assert res_rw.significance_band == ">= 0.10"


def test_engle_granger_cointegrated_and_spurious_control() -> None:
    # Constant hedge ratio cointegrated pair.
    px, py, true_beta, _ = mod.generate_cointegrated_drift_pair(
        n_steps=1000,
        alpha0=0.35,
        beta_start=1.25,
        beta_end=1.25,
        ou_theta=0.12,
        ou_sigma=0.02,
        seed=21,
    )
    eg_coint = mod.engle_granger_test(np.log(px), np.log(py), regression="c", ic="aic")
    assert eg_coint.is_cointegrated_5pct
    assert eg_coint.adf.reject_1pct
    assert abs(eg_coint.beta - float(true_beta[0])) < 0.03
    expected_alpha = 0.35 + math.log(100.0) * (1.0 - 1.25)
    assert abs(eg_coint.alpha - expected_alpha) < 0.15
    assert eg_coint.r_squared > 0.98

    # Spurious independent random walks should show ~5% nominal rejection rate, not high power.
    false_positives = 0
    n_trials = 40
    for s in range(n_trials):
        rx, ry = mod.generate_independent_random_walks(n_steps=800, seed=1000 + s)
        eg_rw = mod.engle_granger_test(np.log(rx), np.log(ry), regression="c", ic="bic")
        if eg_rw.is_cointegrated_5pct:
            false_positives += 1
    assert false_positives <= 8  # nominal ~2 out of 40 at 5%


def test_ou_mle_recovery_optimality_and_edge_cases() -> None:
    theta_true = 0.10
    mu_true = 0.05
    sigma_true = 0.03
    dt = 0.5
    true_hl = math.log(2.0) / theta_true

    path = mod.simulate_ou_process(
        10_000, theta=theta_true, mu=mu_true, sigma=sigma_true, dt=dt, seed=99
    )
    fit = mod.estimate_ou_half_life(path, dt=dt)

    assert fit.is_mean_reverting
    assert math.isclose(fit.phi, math.exp(-theta_true * dt), rel_tol=0.03)
    assert math.isclose(fit.theta, theta_true, rel_tol=0.15)
    assert math.isclose(fit.mu, mu_true, abs_tol=0.02)
    assert math.isclose(fit.sigma, sigma_true, rel_tol=0.05)
    assert math.isclose(fit.half_life, true_hl, rel_tol=0.15)

    # Confirm closed-form MLE maximizes conditional Gaussian log-likelihood locally.
    s0, s1 = path[:-1], path[1:]
    n = s0.size

    def _cond_ll(phi: float, intercept: float, sigma_eps: float) -> float:
        resid = s1 - (intercept + phi * s0)
        v = sigma_eps * sigma_eps
        return -0.5 * n * math.log(2.0 * math.pi * v) - 0.5 * float(np.dot(resid, resid)) / v

    for dphi, dc, ds in [(-1e-3, 0.0, 0.0), (1e-3, 0.0, 0.0), (0.0, 1e-3, 0.0), (0.0, 0.0, 1e-4)]:
        assert fit.log_likelihood >= _cond_ll(
            fit.phi + dphi, fit.intercept + dc, fit.sigma_eps + ds
        )

    # Non-mean-reverting linear trend (phi >= 1).
    trend = np.linspace(0.0, 50.0, 200)
    fit_trend = mod.estimate_ou_half_life(trend, dt=1.0)
    assert not fit_trend.is_mean_reverting
    assert math.isinf(fit_trend.half_life)

    # Oscillatory AR(1) (phi < 0).
    osc = np.array([(-1.0) ** i * 1.0 for i in range(100)], dtype=np.float64)
    fit_osc = mod.estimate_ou_half_life(osc, dt=1.0)
    assert not fit_osc.is_mean_reverting
    assert fit_osc.phi < 0.0
    assert fit_osc.half_life == 0.0

    # Constant series.
    fit_const = mod.estimate_ou_half_life(np.full(50, 3.0), dt=1.0)
    assert not fit_const.is_mean_reverting
    assert fit_const.sigma_eps == 0.0


def test_kalman_matches_batch_ols_at_zero_process_noise_and_tracks_drift() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(4.5, 0.4, size=250)
    y = 0.75 + 1.4 * x + rng.normal(0.0, 0.05, size=250)

    # Zero process noise + diffuse prior converges to exact batch OLS.
    params = mod.KalmanHedgeParams(
        q_alpha=0.0,
        q_beta=0.0,
        obs_var=0.05**2,
        init_var_alpha=1e6,
        init_var_beta=1e6,
        init_alpha=0.0,
        init_beta=0.0,
    )
    kf = mod.kalman_filter_hedge(x, y, params, include_intercept=True)
    alpha_ols, beta_ols, _, _ = mod.ols_hedge_ratio(x, y, include_intercept=True)
    assert math.isclose(float(kf.filt_alpha[-1]), alpha_ols, abs_tol=1e-4)
    assert math.isclose(float(kf.filt_beta[-1]), beta_ols, abs_tol=1e-4)
    assert np.all(kf.filt_var_alpha >= 0.0)
    assert np.all(kf.filt_var_beta >= 0.0)
    assert np.all(kf.pred_var > 0.0)

    # On structural drift, Kalman achieves dramatically lower hedge-ratio RMSE than static OLS.
    px, py, true_beta, _ = mod.generate_cointegrated_drift_pair(
        n_steps=1200, beta_start=1.0, beta_end=1.6, drift_type="regime", seed=33
    )
    mx, my = np.log(px), np.log(py)
    xc, yc = mx - mx[0], my - my[0]
    train = 400
    kf_params = mod.calibrate_kalman_params(xc[:train], yc[:train])
    kf_drift = mod.kalman_filter_hedge(xc, yc, kf_params)
    _, beta_static, _, _ = mod.ols_hedge_ratio(mx[:train], my[:train])
    rmse_kf = float(np.sqrt(np.mean((kf_drift.filt_beta[train:] - true_beta[train:]) ** 2)))
    rmse_ols = float(np.sqrt(np.mean((beta_static - true_beta[train:]) ** 2)))
    assert rmse_kf < 0.35 * rmse_ols


def test_strict_causality_no_lookahead() -> None:
    px, py, _, _ = mod.generate_cointegrated_drift_pair(n_steps=900, seed=17)
    train_size = 300
    t_cut = 650  # index in full price array

    px_pert = px.copy()
    py_pert = py.copy()
    # Apply drastic future shocks strictly after t_cut.
    px_pert[t_cut + 1 :] *= 3.5
    py_pert[t_cut + 1 :] *= 0.25

    cfg = mod.BacktestConfig(entry_z=2.0, exit_z=0.5, stop_z=4.5, cost_bps=5.0)
    fixed_params = mod.KalmanHedgeParams(q_alpha=1e-6, q_beta=1e-4, obs_var=2e-3)

    kf_orig = mod.kalman_filter_hedge(np.log(px), np.log(py), fixed_params)
    kf_pert = mod.kalman_filter_hedge(np.log(px_pert), np.log(py_pert), fixed_params)
    for field in (
        "pred_alpha",
        "pred_beta",
        "filt_alpha",
        "filt_beta",
        "pred_spread",
        "pred_var",
        "z_score",
    ):
        assert np.array_equal(
            getattr(kf_orig, field)[: t_cut + 1],
            getattr(kf_pert, field)[: t_cut + 1],
        )

    # In backtest results, index i corresponds to decision at close (train_size + i)
    # earning return from (train_size + i) to (train_size + i + 1).
    dec_end = t_cut - train_size + 1  # decisions up to and including t_cut
    ret_end = t_cut - train_size  # returns realized up to and including t_cut

    res_kf_1, _ = mod.backtest_kalman_pairs(px, py, train_size=train_size, config=cfg)
    res_kf_2, _ = mod.backtest_kalman_pairs(px_pert, py_pert, train_size=train_size, config=cfg)
    res_ols_1, _, _ = mod.backtest_static_ols_pairs(px, py, train_size=train_size, config=cfg)
    res_ols_2, _, _ = mod.backtest_static_ols_pairs(px_pert, py_pert, train_size=train_size, config=cfg)
    res_bh_1 = mod.backtest_buy_and_hold_equal_weight(px, py, train_size=train_size, config=cfg)
    res_bh_2 = mod.backtest_buy_and_hold_equal_weight(px_pert, py_pert, train_size=train_size, config=cfg)

    for r1, r2 in ((res_kf_1, res_kf_2), (res_ols_1, res_ols_2), (res_bh_1, res_bh_2)):
        assert np.array_equal(r1.positions[:dec_end], r2.positions[:dec_end])
        assert np.array_equal(r1.weights_x[:dec_end], r2.weights_x[:dec_end])
        assert np.array_equal(r1.weights_y[:dec_end], r2.weights_y[:dec_end])
        assert np.array_equal(r1.turnover[:dec_end], r2.turnover[:dec_end])
        assert np.array_equal(r1.costs[:dec_end], r2.costs[:dec_end])
        assert np.array_equal(r1.gross_returns[:ret_end], r2.gross_returns[:ret_end])
        assert np.array_equal(r1.net_returns[:ret_end], r2.net_returns[:ret_end])


def test_transaction_cost_accounting_and_leverage_normalization() -> None:
    px, py, _, _ = mod.generate_cointegrated_drift_pair(n_steps=800, seed=42)
    train_size = 300
    cfg_free = mod.BacktestConfig(entry_z=1.8, exit_z=0.5, cost_bps=0.0)
    cfg_paid = mod.BacktestConfig(entry_z=1.8, exit_z=0.5, cost_bps=10.0)

    r_free, _ = mod.backtest_kalman_pairs(px, py, train_size=train_size, config=cfg_free)
    r_paid, _ = mod.backtest_kalman_pairs(px, py, train_size=train_size, config=cfg_paid)

    # Exact unit gross exposure when in a trade, zero when flat.
    gross_exp = np.abs(r_paid.weights_y) + np.abs(r_paid.weights_x)
    active = r_paid.positions != 0.0
    assert np.allclose(gross_exp[active], 1.0, atol=1e-14)
    assert np.allclose(gross_exp[~active], 0.0, atol=1e-14)

    assert r_free.total_cost == 0.0
    assert np.allclose(r_paid.costs, 10.0 * 1e-4 * r_paid.turnover, atol=1e-15)
    assert np.allclose(r_paid.net_returns, r_paid.gross_returns - r_paid.costs, atol=1e-15)
    assert r_paid.n_trades > 0
    assert r_paid.total_return < r_free.total_return


def test_zscore_position_state_machine() -> None:
    z = np.array([0.0, 2.2, 1.5, 0.4, -2.5, -1.0, -5.0, -2.5, -0.3, -2.5])
    pos = mod.generate_zscore_positions(z, entry_z=2.0, exit_z=0.5, stop_z=4.5)
    expected = np.array([0.0, -1.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    assert np.array_equal(pos, expected)


def test_cointegrated_vs_spurious_random_walk_control() -> None:
    cfg = mod.BacktestConfig(entry_z=2.0, exit_z=0.5, stop_z=4.5, cost_bps=5.0)
    px_c, py_c, beta_c, _ = mod.generate_cointegrated_drift_pair(
        n_steps=1500, beta_start=1.0, beta_end=1.6, drift_type="linear", seed=42
    )
    comp_c = mod.run_scenario_comparison(
        px_c, py_c, train_size=500, config=cfg, scenario_name="coint", true_beta=beta_c
    )
    assert comp_c.kalman_hedge_rmse is not None and comp_c.static_ols_hedge_rmse is not None
    assert comp_c.kalman_hedge_rmse < comp_c.static_ols_hedge_rmse
    assert comp_c.kalman_result.sharpe > comp_c.static_ols_result.sharpe
    assert comp_c.kalman_result.sharpe > 0.5

    # Across random-walk controls, mean post-cost Sharpe should not show spurious positive alpha.
    rw_sharpes = []
    for s in range(10):
        rx, ry = mod.generate_independent_random_walks(n_steps=1200, seed=700 + s)
        cr = mod.run_scenario_comparison(rx, ry, train_size=400, config=cfg, scenario_name="rw")
        rw_sharpes.append(cr.kalman_result.sharpe)
    assert float(np.mean(rw_sharpes)) <= 0.15


def test_run_benchmark_format_and_disclaimer() -> None:
    out = mod.run_benchmark()
    heading_lines = [line for line in out.splitlines() if line.startswith("#")]
    assert len(heading_lines) >= 4
    for h in heading_lines:
        assert h.startswith("### "), f"Expected only '### ' headings, got: {h!r}"
    assert "synthetic simulation for research only, not financial or trading advice" in out.lower()
    assert "Scenario 1:" in out
    assert "Scenario 2:" in out
    assert "Spurious Random Walks" in out
