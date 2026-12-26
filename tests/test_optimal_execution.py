"""Tests for the Almgren-Chriss (2000) optimal execution module."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_finance_lab.optimal_execution import (
    DISCLAIMER,
    ExecutionConfig,
    aggressive_front_loaded_trajectory,
    almgren_chriss_holdings,
    almgren_chriss_trades,
    almgren_chriss_trajectory,
    closed_form_shortfall_stats,
    compare_strategies,
    decay_rate_kappa,
    effective_eta,
    efficient_frontier,
    expected_shortfall_from_trades,
    run_benchmark,
    simulate_execution,
    twap_trajectory,
    variance_shortfall_from_holdings,
    verify_analytical_vs_mc,
    vwap_u_shape_trajectory,
    vwap_u_shape_weights,
)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"initial_shares": 0.0},
        {"initial_price": -1.0},
        {"horizon": 0.0},
        {"n_steps": 0},
        {"sigma": -0.1},
        {"gamma": -1e-7},
        {"eta": 0.0},
        {"epsilon": -0.01},
        {"risk_aversion": -1e-6},
        {"daily_volume": 0.0},
        {"sqrt_impact_coef": -0.1},
        {"u_shape_amplitude": -0.5},
        # Violates strict convexity: eta <= 0.5 * gamma * tau (0.5 * 1e-4 * 1.0 = 5e-5).
        {"gamma": 1e-4, "eta": 5e-5, "horizon": 5.0, "n_steps": 5},
    ],
)
def test_execution_config_validation(kwargs: dict[str, float | int]) -> None:
    with pytest.raises(ValueError):
        ExecutionConfig(**kwargs)


def test_holdings_formula_twap_limit_and_overflow_safety() -> None:
    cfg = ExecutionConfig()
    kappa = decay_rate_kappa(cfg.risk_aversion, cfg.sigma, cfg.eta_tilde, cfg.tau, discrete=True)
    holdings = almgren_chriss_holdings(cfg.initial_shares, cfg.horizon, cfg.n_steps, kappa)

    expected = np.array(
        [
            cfg.initial_shares
            * math.sinh(kappa * (cfg.horizon - j * cfg.tau))
            / math.sinh(kappa * cfg.horizon)
            for j in range(cfg.n_steps + 1)
        ]
    )
    np.testing.assert_allclose(holdings, expected, rtol=1e-12, atol=1e-8)
    assert holdings[0] == pytest.approx(cfg.initial_shares)
    assert holdings[-1] == 0.0
    assert np.all(np.diff(holdings) < 0.0)

    # Zero risk aversion recovers exact TWAP.
    twap_h = almgren_chriss_holdings(cfg.initial_shares, cfg.horizon, cfg.n_steps, kappa=0.0)
    np.testing.assert_allclose(
        twap_h, np.linspace(cfg.initial_shares, 0.0, cfg.n_steps + 1), rtol=1e-14, atol=1e-10
    )

    # Very large kappa*T must not overflow float64.
    big_h = almgren_chriss_holdings(1_000_000.0, 5.0, 20, kappa=400.0)
    assert np.all(np.isfinite(big_h))
    assert big_h[0] == pytest.approx(1_000_000.0)
    assert big_h[-1] == 0.0
    assert big_h[1] < 1e-30


def test_discrete_vs_continuous_kappa_and_euler_lagrange_optimality() -> None:
    cfg = ExecutionConfig(n_steps=20, horizon=5.0, risk_aversion=1e-6)
    eta_t = effective_eta(cfg.gamma, cfg.eta, cfg.tau)
    assert eta_t == pytest.approx(cfg.eta_tilde)

    k_disc = decay_rate_kappa(cfg.risk_aversion, cfg.sigma, eta_t, cfg.tau, discrete=True)
    k_cont = decay_rate_kappa(cfg.risk_aversion, cfg.sigma, eta_t, cfg.tau, discrete=False)
    assert 2.0 * (math.cosh(k_disc * cfg.tau) - 1.0) == pytest.approx(
        (k_cont * cfg.tau) ** 2, rel=1e-12
    )

    traj = almgren_chriss_trajectory(cfg)
    x = traj.holdings
    # First-order condition for interior holdings x_1 .. x_{N-1}:
    # dU/dx_j = (2*eta_tilde/tau)*(2*x_j - x_{j-1} - x_{j+1}) + 2*lambda*sigma^2*tau*x_j = 0.
    grad = (
        (2.0 * eta_t / cfg.tau) * (2.0 * x[1:-1] - x[:-2] - x[2:])
        + 2.0 * cfg.risk_aversion * (cfg.sigma**2) * cfg.tau * x[1:-1]
    )
    scale = (2.0 * eta_t / cfg.tau) * cfg.initial_shares
    assert np.max(np.abs(grad)) / scale < 1e-14

    # Random feasible perturbations strictly worsen utility.
    rng = np.random.default_rng(123)
    for _ in range(50):
        delta = rng.normal(0.0, 5_000.0, size=cfg.n_steps - 1)
        x_pert = x.copy()
        x_pert[1:-1] = np.clip(x_pert[1:-1] + delta, 0.0, cfg.initial_shares)
        n_pert = almgren_chriss_trades(x_pert)
        u_pert = (
            expected_shortfall_from_trades(n_pert, cfg)
            + cfg.risk_aversion * variance_shortfall_from_holdings(x_pert, cfg)
        )
        assert u_pert >= traj.objective - 1e-6


@pytest.mark.parametrize(
    "lam",
    [0.0, 1e-12, 1e-9, 1e-7, 1e-6, 1e-5, 1e-3, 1e-2, 10.0],
)
def test_closed_form_matches_direct_trajectory_sums(lam: float) -> None:
    cfg = ExecutionConfig(risk_aversion=lam)
    traj = almgren_chriss_trajectory(cfg, risk_aversion=lam)
    cf_mean, cf_var = closed_form_shortfall_stats(cfg, risk_aversion=lam)

    assert math.isfinite(cf_mean) and math.isfinite(cf_var)
    assert cf_mean == pytest.approx(traj.expected_shortfall, rel=1e-11, abs=1e-6)
    assert cf_var == pytest.approx(traj.variance_shortfall, rel=1e-11, abs=1e-4)


def test_single_step_liquidation_has_zero_variance() -> None:
    cfg = ExecutionConfig(n_steps=1, horizon=1.0, gamma=2.5e-7, eta=2.5e-6)
    cf_mean, cf_var = closed_form_shortfall_stats(cfg)
    traj = almgren_chriss_trajectory(cfg)
    expected_is = (
        0.5 * cfg.gamma * (cfg.initial_shares**2)
        + cfg.epsilon * cfg.initial_shares
        + (cfg.eta_tilde / cfg.tau) * (cfg.initial_shares**2)
    )
    assert cf_var == 0.0
    assert traj.variance_shortfall == 0.0
    assert cf_mean == pytest.approx(expected_is, rel=1e-12)
    assert traj.expected_shortfall == pytest.approx(expected_is, rel=1e-12)


def test_efficient_frontier_monotonicity() -> None:
    cfg = ExecutionConfig()
    lambdas = (1e-9, 1e-8, 1e-7, 5e-7, 1e-6, 3e-6, 1e-5)
    pts = efficient_frontier(cfg, lambdas)
    assert len(pts) == len(lambdas)

    for prev, curr in zip(pts[:-1], pts[1:]):
        assert curr.kappa_horizon > prev.kappa_horizon
        assert curr.expected_shortfall > prev.expected_shortfall
        assert curr.std_shortfall < prev.std_shortfall
        assert curr.variance_shortfall < prev.variance_shortfall
        assert curr.first_step_fraction > prev.first_step_fraction


def test_zero_volatility_mc_matches_exact_impact_laws() -> None:
    cfg = ExecutionConfig(sigma=0.0)
    twap = twap_trajectory(cfg)
    res_lin = simulate_execution(twap.trades, cfg, n_episodes=16, seed=7, impact_mode="linear")
    assert res_lin.std_shortfall == pytest.approx(0.0, abs=1e-9)
    assert res_lin.mean_shortfall == pytest.approx(twap.expected_shortfall, rel=1e-12)

    # Check exact square-root impact formula with sigma_ref > 0.
    cfg_sqrt = ExecutionConfig(sigma=0.0, sqrt_impact_coef=0.6)
    res_zero_coef = simulate_execution(
        twap.trades, cfg_sqrt, n_episodes=8, seed=7, impact_mode="sqrt"
    )
    expected_zero_coef = (
        0.5 * cfg_sqrt.gamma * (cfg_sqrt.initial_shares**2)
        - 0.5 * cfg_sqrt.gamma * float(np.sum(twap.trades**2))
        + cfg_sqrt.epsilon * cfg_sqrt.initial_shares
    )
    assert res_zero_coef.mean_shortfall == pytest.approx(expected_zero_coef, rel=1e-12)

    # Under u_shape liquidity with sqrt impact, vwap_u_shape minimizes temporary impact by Jensen's inequality.
    cfg_u = ExecutionConfig(u_shape_amplitude=2.0)
    trades_vwap = vwap_u_shape_trajectory(cfg_u).trades
    trades_twap = twap_trajectory(cfg_u).trades
    trades_aggr = aggressive_front_loaded_trajectory(cfg_u).trades

    mc_vwap = simulate_execution(
        trades_vwap, cfg_u, n_episodes=4000, seed=42, impact_mode="sqrt", liquidity_mode="u_shape"
    )
    mc_twap = simulate_execution(
        trades_twap, cfg_u, n_episodes=4000, seed=42, impact_mode="sqrt", liquidity_mode="u_shape"
    )
    mc_aggr = simulate_execution(
        trades_aggr, cfg_u, n_episodes=4000, seed=42, impact_mode="sqrt", liquidity_mode="u_shape"
    )
    w = vwap_u_shape_weights(cfg_u.n_steps, 2.0)
    assert np.sum(w) == pytest.approx(1.0)
    np.testing.assert_allclose(w, w[::-1], rtol=1e-14)
    assert w[0] > w[cfg_u.n_steps // 2]

    # Exact permanent + spread + sqrt temporary impact cost check (noiseless expected value).
    rel_liq = w * cfg_u.n_steps

    def exact_sqrt_temp_impact(trades: np.ndarray) -> float:
        rate = trades / cfg_u.tau
        return float(
            np.sum(
                trades
                * cfg_u.sqrt_impact_coef
                * cfg_u.sigma
                * np.sqrt(rate / (cfg_u.daily_volume * rel_liq))
            )
        )

    assert exact_sqrt_temp_impact(trades_vwap) < exact_sqrt_temp_impact(trades_twap)
    assert exact_sqrt_temp_impact(trades_vwap) < exact_sqrt_temp_impact(trades_aggr)
    assert mc_vwap.std_shortfall < mc_twap.std_shortfall
    assert mc_aggr.std_shortfall < mc_vwap.std_shortfall


def test_analytical_vs_mc_verification_and_strategy_comparison() -> None:
    cfg = ExecutionConfig()
    rows = verify_analytical_vs_mc(cfg, (1e-9, 1e-7, 1e-6, 1e-5), n_episodes=5000, seed=42)
    for r in rows:
        assert abs(r.mean_z_score) < 3.0
        assert r.std_rel_err < 0.05

    cmp_lin = {
        r.strategy: r
        for r in compare_strategies(cfg, n_episodes=4000, seed=42, impact_mode="linear")
    }
    assert set(cmp_lin.keys()) == {
        "almgren_chriss",
        "twap",
        "vwap_u_shape",
        "aggressive_front_loaded",
    }
    # Under linear impact, Almgren-Chriss minimizes mean-variance utility U.
    assert cmp_lin["almgren_chriss"].utility < cmp_lin["twap"].utility
    assert cmp_lin["almgren_chriss"].utility < cmp_lin["vwap_u_shape"].utility
    assert cmp_lin["almgren_chriss"].utility < cmp_lin["aggressive_front_loaded"].utility


def test_run_benchmark_format_and_disclaimer() -> None:
    report = run_benchmark(n_episodes=500, seed=42)
    assert DISCLAIMER in report
    headings = [line for line in report.splitlines() if line.startswith("#")]
    assert len(headings) >= 4
    for h in headings:
        assert h.startswith("### "), f"Unexpected heading level: {h}"
    for token in (
        "almgren_chriss",
        "twap",
        "vwap_u_shape",
        "aggressive_front_loaded",
        "E[IS] Exact",
        "Std[IS] MC",
        "Square-Root Temporary Impact",
        "U-Shaped Liquidity",
    ):
        assert token in report
