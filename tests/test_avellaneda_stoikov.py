"""Tests for the Avellaneda-Stoikov (2008) market-making simulator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_finance_lab.avellaneda_stoikov import (
    DISCLAIMER,
    MarketConfig,
    _simulate_with_shocks,
    compare_strategies,
    fill_intensity,
    fill_probability,
    optimal_quotes,
    optimal_spread,
    reservation_price,
    run_benchmark,
    simulate_strategy,
    summarize_batch,
    sweep_gamma,
)


def test_reservation_price_exact() -> None:
    assert reservation_price(100.0, 0, 0.1, 2.0, 1.0) == pytest.approx(100.0)
    assert reservation_price(100.0, 3, 0.1, 2.0, 0.5) == pytest.approx(99.4)
    assert reservation_price(100.0, -2, 0.25, 2.0, 1.0) == pytest.approx(102.0)
    assert reservation_price(100.0, 5, 0.5, 3.0, 0.0) == pytest.approx(100.0)

    q = np.array([-2.0, 0.0, 2.0])
    r = reservation_price(100.0, q, 0.1, 2.0, 1.0)
    np.testing.assert_allclose(r, np.array([100.8, 100.0, 99.2]))


def test_optimal_spread_exact_and_zero_gamma_limit() -> None:
    gamma, sigma, time_left, k = 0.1, 2.0, 0.75, 1.5
    expected = gamma * (sigma**2) * time_left + (2.0 / gamma) * math.log(1.0 + gamma / k)
    assert optimal_spread(gamma, sigma, time_left, k) == pytest.approx(expected, rel=1e-12)
    assert optimal_spread(gamma, sigma, 0.0, k) == pytest.approx(
        (2.0 / gamma) * math.log(1.0 + gamma / k), rel=1e-12
    )
    # As gamma -> 0+, optimal spread approaches 2 / k.
    assert optimal_spread(1e-9, sigma, time_left, k) == pytest.approx(2.0 / k, rel=1e-7)


def test_optimal_quotes_symmetry_around_reservation_price() -> None:
    s, q, gamma, sigma, t_left, k = 101.25, 3, 0.1, 2.0, 0.8, 1.5
    bid, ask, bid_d, ask_d = optimal_quotes(s, q, gamma, sigma, t_left, k)
    r = reservation_price(s, q, gamma, sigma, t_left)
    spread = optimal_spread(gamma, sigma, t_left, k)

    assert 0.5 * (bid + ask) == pytest.approx(r, rel=1e-12)
    assert ask - bid == pytest.approx(spread, rel=1e-12)
    assert bid_d + ask_d == pytest.approx(spread, rel=1e-12)
    assert bid_d == pytest.approx(s - bid, rel=1e-12)
    assert ask_d == pytest.approx(ask - s, rel=1e-12)


def test_fill_intensity_and_probability() -> None:
    a, k, dt = 140.0, 1.5, 0.005
    delta = np.array([-0.5, 0.0, 0.8])
    expected_lam = a * np.exp(-k * delta)
    np.testing.assert_allclose(fill_intensity(delta, a, k), expected_lam, rtol=1e-12)

    p_clipped = fill_probability(delta, a, k, dt, clip_negative_delta=True)
    expected_p_clipped = 1.0 - np.exp(-a * np.exp(-k * np.maximum(delta, 0.0)) * dt)
    np.testing.assert_allclose(p_clipped, expected_p_clipped, rtol=1e-12)
    assert p_clipped[0] == pytest.approx(p_clipped[1], rel=1e-12)
    assert np.all((p_clipped >= 0.0) & (p_clipped <= 1.0))

    p_unclipped = fill_probability(delta, a, k, dt, clip_negative_delta=False)
    expected_p_unclipped = 1.0 - np.exp(-expected_lam * dt)
    np.testing.assert_allclose(p_unclipped, expected_p_unclipped, rtol=1e-12)
    assert p_unclipped[0] > p_unclipped[1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sigma": -0.1},
        {"horizon": 0.0},
        {"n_steps": 0},
        {"arrival_rate_a": -1.0},
        {"decay_k": 0.0},
        {"gamma": 0.0},
        {"inventory_cap": 0},
        {"fixed_half_spread": -0.01},
        {"jump_rate": -1.0},
        {"jump_std": -1.0},
        {"adverse_selection_impact": -0.1},
    ],
)
def test_market_config_validation(kwargs: dict[str, float | int]) -> None:
    with pytest.raises(ValueError):
        MarketConfig(**kwargs)


def test_zero_arrival_rate_produces_zero_activity() -> None:
    cfg = MarketConfig(arrival_rate_a=0.0)
    for strat in ("avellaneda_stoikov", "symmetric_fixed", "inventory_capped"):
        res = simulate_strategy(strat, cfg, n_episodes=32, seed=7)
        np.testing.assert_array_equal(res.fill_counts, 0)
        np.testing.assert_array_equal(res.max_abs_inventory, 0)
        np.testing.assert_array_equal(res.terminal_pnl, 0.0)
        np.testing.assert_array_equal(res.max_drawdown, 0.0)


def test_deterministic_round_trip_pnl_and_adverse_selection_sign() -> None:
    cfg = MarketConfig(
        s0=100.0,
        sigma=0.0,
        horizon=1.0,
        n_steps=10,
        arrival_rate_a=1000.0,
        decay_k=1.0,
        fixed_half_spread=0.5,
    )
    ds = np.zeros((10, 1))
    u_zero = np.zeros((10, 1))
    res = _simulate_with_shocks("symmetric_fixed", cfg, ds, u_zero, u_zero)
    assert res.terminal_pnl[0] == pytest.approx(10.0, rel=1e-12)
    assert res.fill_counts[0] == 20
    assert res.max_abs_inventory[0] == 0

    # One-sided bid fill with adverse selection must move midprice down against the MM.
    cfg_adv = MarketConfig(
        s0=100.0,
        sigma=0.0,
        horizon=1.0,
        n_steps=1,
        arrival_rate_a=1000.0,
        decay_k=1.0,
        fixed_half_spread=0.5,
        adverse_selection_impact=0.3,
    )
    u_bid = np.zeros((1, 1))
    u_ask = np.ones((1, 1))
    res_adv = _simulate_with_shocks("symmetric_fixed", cfg_adv, np.zeros((1, 1)), u_bid, u_ask)
    # Buy at 99.5, mid drops to 99.7 -> MtM PnL = 0.5 - 0.3 = 0.2.
    assert res_adv.terminal_pnl[0] == pytest.approx(0.2, rel=1e-12)


def test_inventory_cap_is_strictly_enforced() -> None:
    cfg = MarketConfig(
        s0=100.0,
        sigma=2.0,
        horizon=1.0,
        n_steps=200,
        arrival_rate_a=400.0,
        decay_k=0.5,
        inventory_cap=3,
    )
    res = simulate_strategy("inventory_capped", cfg, n_episodes=200, seed=123)
    assert int(np.max(res.max_abs_inventory)) <= cfg.inventory_cap
    assert int(np.max(res.terminal_abs_inventory)) <= cfg.inventory_cap


def test_reproducibility_and_summary_metrics() -> None:
    cfg = MarketConfig(gamma=0.1)
    r1 = simulate_strategy("avellaneda_stoikov", cfg, n_episodes=64, seed=99)
    r2 = simulate_strategy("avellaneda_stoikov", cfg, n_episodes=64, seed=99)
    np.testing.assert_array_equal(r1.terminal_pnl, r2.terminal_pnl)
    np.testing.assert_array_equal(r1.fill_counts, r2.fill_counts)

    m = summarize_batch(r1, cfg.gamma)
    assert m.n_episodes == 64
    assert m.sharpe == pytest.approx(m.mean_pnl / m.std_pnl, rel=1e-12)
    assert m.worst_max_drawdown >= m.mean_max_drawdown >= 0.0
    assert m.max_inventory >= m.mean_max_inventory >= 0.0


def test_avellaneda_stoikov_reduces_inventory_risk_and_gamma_monotonicity() -> None:
    cfg = MarketConfig(gamma=0.1)
    metrics = {m.strategy: m for m in compare_strategies(cfg, n_episodes=500, seed=42)}
    a_s = metrics["avellaneda_stoikov"]
    sym = metrics["symmetric_fixed"]

    assert a_s.std_pnl < sym.std_pnl
    assert a_s.mean_max_inventory < sym.mean_max_inventory
    assert a_s.mean_max_drawdown < sym.mean_max_drawdown
    assert a_s.sharpe > sym.sharpe

    swept = [
        m for m in sweep_gamma((0.01, 0.1, 0.5), n_episodes=400, seed=42)
        if m.strategy == "avellaneda_stoikov"
    ]
    assert swept[0].mean_spread < swept[1].mean_spread < swept[2].mean_spread
    assert swept[0].mean_max_inventory > swept[1].mean_max_inventory > swept[2].mean_max_inventory


def test_toxicity_and_jumps_increase_risk_and_reduce_pnl() -> None:
    base_cfg = MarketConfig(gamma=0.1)
    toxic_cfg = MarketConfig(
        gamma=0.1,
        jump_rate=10.0,
        jump_std=1.0,
        adverse_selection_impact=0.25,
    )
    base = {m.strategy: m for m in compare_strategies(base_cfg, n_episodes=500, seed=42)}
    toxic = {m.strategy: m for m in compare_strategies(toxic_cfg, n_episodes=500, seed=42)}

    for strat in ("avellaneda_stoikov", "symmetric_fixed", "inventory_capped"):
        assert toxic[strat].mean_pnl < base[strat].mean_pnl
        assert toxic[strat].std_pnl > base[strat].std_pnl
        assert toxic[strat].mean_max_drawdown > base[strat].mean_max_drawdown


def test_run_benchmark_format_and_disclaimer() -> None:
    report = run_benchmark(n_episodes=200, seed=42)
    assert DISCLAIMER in report
    heading_lines = [line for line in report.splitlines() if line.startswith("#")]
    assert len(heading_lines) >= 3
    for line in heading_lines:
        assert line.startswith("### "), f"Unexpected heading level: {line}"
    for token in (
        "avellaneda_stoikov",
        "symmetric_fixed",
        "inventory_capped",
        "Mean PnL",
        "Std PnL",
        "Sharpe",
        "Mean MDD",
        "Mean Fills",
    ):
        assert token in report
