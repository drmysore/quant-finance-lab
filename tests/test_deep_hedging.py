"""Unit and out-of-sample tests for quant_finance_lab.deep_hedging.

Synthetic simulation for research only, not financial or trading advice.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from quant_finance_lab.deep_hedging import (
    DeepHedgingPolicy,
    DeepHedgingTrainConfig,
    HedgingMarketConfig,
    _smooth_positive_part,
    build_state_features,
    compute_bsm_baseline_deltas,
    compute_hedging_pnl_numpy,
    compute_hedging_pnl_torch,
    empirical_cvar,
    empirical_entropic_risk,
    evaluate_policy,
    fair_call_premium,
    leland_adjusted_vol,
    run_market_comparison,
    simulate_market_paths,
    train_deep_hedger,
)
from quant_finance_lab.stochastic_vol import bsm_price


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        HedgingMarketConfig(market="sabr")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HedgingMarketConfig(s0=-100.0)
    with pytest.raises(ValueError):
        HedgingMarketConfig(n_steps=0)
    with pytest.raises(ValueError):
        HedgingMarketConfig(rho=1.0)
    with pytest.raises(ValueError):
        simulate_market_paths(HedgingMarketConfig(), n_paths=101, antithetic=True)


def test_gbm_and_heston_simulators() -> None:
    gbm_cfg = HedgingMarketConfig(market="gbm", s0=100.0, maturity=0.25, n_steps=15, drift=0.02, sigma=0.20)
    p1 = simulate_market_paths(gbm_cfg, n_paths=2000, seed=7, antithetic=True)
    p2 = simulate_market_paths(gbm_cfg, n_paths=2000, seed=7, antithetic=True)
    assert p1.spots.shape == (2000, 16)
    assert p1.variances is None
    assert np.allclose(p1.spots[:, 0], 100.0)
    assert np.array_equal(p1.spots, p2.spots)
    expected_mean = 100.0 * math.exp(0.02 * 0.25)
    assert abs(float(np.mean(p1.spots[:, -1])) - expected_mean) < 0.5

    heston_cfg = HedgingMarketConfig(
        market="heston", s0=100.0, maturity=0.25, n_steps=12, rate=0.01, v0=0.04, theta=0.04, xi=0.5, rho=-0.7
    )
    hp = simulate_market_paths(heston_cfg, n_paths=200, seed=11, antithetic=True)
    assert hp.spots.shape == (200, 13)
    assert hp.variances is not None and hp.variances.shape == (200, 13)
    assert np.allclose(hp.spots[:, 0], 100.0)
    assert np.allclose(hp.variances[:, 0], 0.04)
    assert np.all(hp.spots > 0.0)
    assert np.all(hp.variances >= 0.0)

    # Premium uses BSM for GBM and requires train_paths for Heston.
    assert math.isclose(
        fair_call_premium(gbm_cfg),
        float(bsm_price(100.0, 100.0, 0.25, 0.0, 0.20, "call")),
        rel_tol=1e-12,
    )
    with pytest.raises(ValueError):
        fair_call_premium(heston_cfg, train_paths=None)
    h_prem = fair_call_premium(heston_cfg, train_paths=hp)
    assert h_prem > 0.0


def test_risk_measures_exactness_and_stability() -> None:
    # Exact small sample CVaR-95.
    losses = np.arange(1.0, 21.0, dtype=np.float64)
    # 95th percentile is 19.05; mean((x - 19.05)+) / 0.05 = (0.95/20) / 0.05 = 0.95 -> 20.0.
    assert math.isclose(empirical_cvar(losses, alpha=0.95), 20.0, rel_tol=1e-12)

    # Gaussian analytic parity for both CVaR-95 and entropic risk.
    rng = np.random.default_rng(123)
    mu, sigma = 1.5, 2.0
    pnl = rng.normal(mu, sigma, size=100_000)
    z95 = 1.6448536269514722
    pdf95 = math.exp(-0.5 * z95 * z95) / math.sqrt(2.0 * math.pi)
    expected_cvar = -mu + sigma * pdf95 / 0.05
    assert abs(empirical_cvar(-pnl, alpha=0.95) - expected_cvar) < 0.06

    lam = 0.4
    expected_ent = -mu + 0.5 * lam * sigma * sigma
    assert abs(empirical_entropic_risk(pnl, risk_aversion=lam) - expected_ent) < 0.05

    # Overflow safety under huge magnitudes.
    huge_pnl = np.array([-10_000.0, -9_999.0, 10_000.0], dtype=np.float64)
    val = empirical_entropic_risk(huge_pnl, risk_aversion=2.0)
    assert math.isfinite(val)
    assert val > 9_999.0

    # Higher risk aversion increases entropic risk for non-degenerate PnL.
    assert empirical_entropic_risk(pnl, risk_aversion=0.8) > empirical_entropic_risk(pnl, risk_aversion=0.2)

    # Smooth positive part is exact outside (0, eps) and bounded within eps/2 inside.
    x = torch.linspace(-0.02, 0.02, 201)
    eps = 0.004
    sp = _smooth_positive_part(x, eps)
    exact = torch.relu(x)
    assert torch.allclose(sp[x <= 0.0], exact[x <= 0.0])
    assert torch.allclose(sp[x >= eps], exact[x >= eps], atol=eps)
    assert float(torch.max(torch.abs(sp - exact))) <= 0.5 * eps + 1e-7

    with pytest.raises(ValueError):
        empirical_cvar(losses, alpha=1.0)
    with pytest.raises(ValueError):
        empirical_entropic_risk(pnl, risk_aversion=0.0)


def test_pnl_accounting_numpy_torch_parity_and_costs() -> None:
    spots = np.array([[100.0, 102.0, 99.0, 105.0]], dtype=np.float64)
    deltas = np.array([[0.5, 0.8, 0.2]], dtype=np.float64)
    grid = np.array([0.0, 0.1, 0.2, 0.3], dtype=np.float64)
    strike, premium, cost_rate, rate = 100.0, 3.0, 0.01, 0.0

    pnl_np, cost_np, turn_np = compute_hedging_pnl_numpy(spots, deltas, strike, premium, cost_rate, grid, rate=rate)
    expected_gain = 0.5 * (102.0 - 100.0) + 0.8 * (99.0 - 102.0) + 0.2 * (105.0 - 99.0)
    expected_turn = abs(0.5 - 0.0) + abs(0.8 - 0.5) + abs(0.2 - 0.8)
    expected_cost = 0.01 * (100.0 * 0.5 + 102.0 * 0.3 + 99.0 * 0.6)
    expected_pnl = 3.0 + expected_gain - expected_cost - 5.0
    assert math.isclose(float(turn_np[0]), expected_turn, rel_tol=1e-12)
    assert math.isclose(float(cost_np[0]), expected_cost, rel_tol=1e-12)
    assert math.isclose(float(pnl_np[0]), expected_pnl, rel_tol=1e-12)

    # Parity with nonzero interest rate.
    r = 0.05
    pnl_np_r, cost_np_r, turn_np_r = compute_hedging_pnl_numpy(spots, deltas, strike, premium, cost_rate, grid, rate=r)
    t_mat = float(grid[-1])
    pnl_t, cost_t, turn_t = compute_hedging_pnl_torch(
        spots=torch.from_numpy(spots.astype(np.float32)),
        deltas=torch.from_numpy(deltas.astype(np.float32)),
        strike=strike,
        premium=premium,
        cost_rate=cost_rate,
        comp_curr=torch.from_numpy(np.exp(r * (t_mat - grid[:-1])).astype(np.float32)),
        comp_next=torch.from_numpy(np.exp(r * (t_mat - grid[1:])).astype(np.float32)),
        growth=torch.from_numpy(np.exp(r * np.diff(grid)).astype(np.float32)),
        maturity_factor=math.exp(r * t_mat),
    )
    assert np.allclose(pnl_np_r, pnl_t.numpy(), atol=1e-4)
    assert np.allclose(cost_np_r, cost_t.numpy(), atol=1e-4)
    assert np.allclose(turn_np_r, turn_t.numpy(), atol=1e-4)


def test_leland_adjustment_and_bsm_baseline_replication() -> None:
    dt = 1.0 / 365.0
    sigma = 0.20
    assert leland_adjusted_vol(sigma, 0.0, dt) == sigma
    sig_l = float(leland_adjusted_vol(sigma, 0.005, dt))
    expected = sigma * math.sqrt(1.0 + math.sqrt(8.0 / math.pi) * 0.005 / (sigma * math.sqrt(dt)))
    assert math.isclose(sig_l, expected, rel_tol=1e-12)
    assert sig_l > sigma

    cfg = HedgingMarketConfig(market="gbm", s0=100.0, strike=100.0, maturity=30.0 / 365.0, n_steps=30, sigma=0.20)
    paths = simulate_market_paths(cfg, n_paths=1000, seed=99, antithetic=True)
    p0 = fair_call_premium(cfg)

    d_bsm = compute_bsm_baseline_deltas(cfg, paths, cost_rate=0.0, leland=False)
    d_lel0 = compute_bsm_baseline_deltas(cfg, paths, cost_rate=0.0, leland=True)
    assert np.allclose(d_bsm, d_lel0, atol=1e-14)

    # Zero-cost discrete BSM delta hedge dramatically slashes std vs unhedged.
    pnl_u, _, _ = compute_hedging_pnl_numpy(paths.spots, np.zeros_like(d_bsm), cfg.strike, p0, 0.0, paths.time_grid)
    pnl_b, _, _ = compute_hedging_pnl_numpy(paths.spots, d_bsm, cfg.strike, p0, 0.0, paths.time_grid)
    assert float(np.std(pnl_b)) < 0.25 * float(np.std(pnl_u))


@pytest.mark.parametrize("policy_type", ["no_trade_band", "recurrent_mlp"])
def test_policy_causality_and_bounds(policy_type: str) -> None:
    cfg = HedgingMarketConfig(market="heston", n_steps=10)
    paths = simulate_market_paths(cfg, n_paths=8, seed=3, antithetic=True)
    spots_t = torch.from_numpy(paths.spots.astype(np.float32))
    vars_t = torch.from_numpy(paths.variances.astype(np.float32))  # type: ignore[union-attr]
    grid_t = torch.from_numpy(paths.time_grid.astype(np.float32))

    feats = build_state_features(cfg, spots_t, vars_t, grid_t)
    assert feats.shape == (8, 10, 6)

    torch.manual_seed(0)
    policy = DeepHedgingPolicy(n_features=feats.shape[-1], hidden_dim=16, n_layers=2, policy_type=policy_type)  # type: ignore[arg-type]
    # Perturb weights so deltas are non-trivial.
    with torch.no_grad():
        for p in policy.parameters():
            p.add_(0.2 * torch.randn_like(p))
    d_orig = policy(feats)
    assert torch.all(d_orig >= 0.0) and torch.all(d_orig <= 1.0)

    # Strictly causal: perturbing future states t >= 5 must not alter deltas at t < 5.
    spots_pert = spots_t.clone()
    vars_pert = vars_t.clone()
    spots_pert[:, 5:] *= 1.3
    vars_pert[:, 5:] *= 1.5
    feats_pert = build_state_features(cfg, spots_pert, vars_pert, grid_t)
    d_pert = policy(feats_pert)
    assert torch.allclose(d_orig[:, :5], d_pert[:, :5], atol=1e-6)
    assert not torch.allclose(d_orig[:, 5:], d_pert[:, 5:])


def test_deep_hedging_oos_risk_reduction_and_turnover_response() -> None:
    cfg = HedgingMarketConfig(market="gbm", s0=100.0, strike=100.0, maturity=30.0 / 365.0, n_steps=20, sigma=0.20)
    tr = simulate_market_paths(cfg, n_paths=2048, seed=101, antithetic=True)
    va = simulate_market_paths(cfg, n_paths=512, seed=202, antithetic=True)
    te = simulate_market_paths(cfg, n_paths=2048, seed=303, antithetic=True)
    p0 = fair_call_premium(cfg)

    pnl_u, _, _ = compute_hedging_pnl_numpy(
        te.spots, np.zeros((te.n_paths, te.n_steps)), cfg.strike, p0, 0.0, te.time_grid
    )
    unhedged_cvar = empirical_cvar(-pnl_u, alpha=0.95)
    unhedged_ent = empirical_entropic_risk(pnl_u, risk_aversion=0.5)

    # CVaR-95 training at c=0 and c=0.01 (turnover must shrink with higher cost).
    res_c0 = train_deep_hedger(
        cfg, tr, va, cost_rate=0.0,
        train_cfg=DeepHedgingTrainConfig(risk_measure="cvar", epochs=25, batch_size=1024, lr=2e-2, seed=1),
        premium=p0,
    )
    m_c0, _ = evaluate_policy(res_c0.policy, cfg, te, p0, 0.0, "deep_cvar_c0")
    assert m_c0.cvar_95 < 0.4 * unhedged_cvar

    res_c1 = train_deep_hedger(
        cfg, tr, va, cost_rate=0.01,
        train_cfg=DeepHedgingTrainConfig(risk_measure="cvar", epochs=25, batch_size=1024, lr=2e-2, seed=1),
        premium=p0,
    )
    m_c1, _ = evaluate_policy(res_c1.policy, cfg, te, p0, 0.01, "deep_cvar_c1")
    assert m_c1.mean_turnover < m_c0.mean_turnover

    # Entropic utility training on GBM reduces entropic risk dramatically vs unhedged.
    res_ent = train_deep_hedger(
        cfg, tr, va, cost_rate=0.0,
        train_cfg=DeepHedgingTrainConfig(risk_measure="entropic", epochs=25, batch_size=1024, lr=2e-2, seed=2),
        premium=p0,
    )
    m_ent, _ = evaluate_policy(res_ent.policy, cfg, te, p0, 0.0, "deep_ent_c0")
    assert m_ent.entropic_risk < 0.3 * unhedged_ent

    # Classic semi-recurrent MLP trains cleanly without NaNs.
    res_rec = train_deep_hedger(
        cfg, tr, va, cost_rate=0.002,
        train_cfg=DeepHedgingTrainConfig(
            risk_measure="cvar", policy_type="recurrent_mlp", hidden_dim=16, epochs=5, batch_size=1024, seed=3
        ),
        premium=p0,
    )
    m_rec, _ = evaluate_policy(res_rec.policy, cfg, te, p0, 0.002, "deep_rec")
    assert math.isfinite(m_rec.cvar_95) and math.isfinite(m_rec.entropic_risk)


def test_run_market_comparison_smoke_and_heston_oos() -> None:
    cfg = HedgingMarketConfig(market="heston", s0=100.0, strike=100.0, maturity=30.0 / 365.0, n_steps=15)
    rows, p0, wall = run_market_comparison(
        cfg, costs=(0.0, 0.005), n_train=1024, n_val=512, n_test=1024, epochs=15, seed=7
    )
    assert p0 > 0.0 and wall > 0.0
    assert len(rows) == 10  # 2 costs x 5 strategies
    names = {r.strategy for r in rows}
    assert names == {"unhedged", "bsm_delta", "leland_delta", "deep_cvar95", "deep_entropic"}
    for r in rows:
        assert math.isfinite(r.mean_pnl) and math.isfinite(r.std_pnl)
        assert math.isfinite(r.cvar_95) and math.isfinite(r.entropic_risk)
        assert r.mean_turnover >= 0.0 and r.mean_cost >= 0.0
    # At c=0, Deep Hedging beats unhedged risk by a wide margin.
    c0 = {r.strategy: r for r in rows if r.cost_rate == 0.0}
    assert c0["deep_cvar95"].cvar_95 < 0.6 * c0["unhedged"].cvar_95
    assert c0["deep_entropic"].entropic_risk < 0.6 * c0["unhedged"].entropic_risk
