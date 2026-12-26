"""Tests for quant_finance_lab.stochastic_vol."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_finance_lab.stochastic_vol import (
    GARCHParams,
    HestonParams,
    bsm_greeks,
    bsm_greeks_fd,
    bsm_price,
    compare_oos_volatility_forecasts,
    fit_garch11_qmle,
    garch11_nll_and_grad,
    heston_iv_surface,
    heston_martingale_check,
    implied_volatility,
    implied_volatility_brent,
    implied_volatility_newton,
    norm_cdf,
    put_call_parity_residual,
    qlike_loss,
    run_benchmark,
    simulate_garch11,
    simulate_heston,
)


def test_norm_cdf_matches_math_erfc() -> None:
    xs = np.array([-8.0, -3.5, -1.0, 0.0, 0.7, 2.3, 8.0])
    got = norm_cdf(xs)
    expected = np.array([0.5 * math.erfc(-x / math.sqrt(2.0)) for x in xs])
    np.testing.assert_allclose(got, expected, rtol=1e-14, atol=1e-15)
    assert norm_cdf(0.0) == pytest.approx(0.5, abs=1e-15)


def test_bsm_price_boundaries_and_vectorization() -> None:
    assert bsm_price(100.0, 95.0, 0.0, 0.05, 0.2, "call") == pytest.approx(5.0)
    assert bsm_price(100.0, 95.0, 0.0, 0.05, 0.2, "put") == pytest.approx(0.0)
    assert bsm_price(100.0, 100.0, 1.0, 0.05, 0.0, "call") == pytest.approx(
        100.0 - 100.0 * math.exp(-0.05)
    )
    strikes = np.array([90.0, 100.0, 110.0])
    prices = bsm_price(100.0, strikes, 0.5, 0.03, 0.25, "call")
    assert isinstance(prices, np.ndarray)
    assert prices.shape == (3,)
    assert prices[0] > prices[1] > prices[2] > 0.0


@pytest.mark.parametrize("strike,t,q", [(85.0, 0.25, 0.0), (100.0, 1.0, 0.02), (120.0, 2.0, 0.04)])
def test_put_call_parity(strike: float, t: float, q: float) -> None:
    res = put_call_parity_residual(100.0, strike, t, 0.05, 0.28, dividend_yield=q)
    assert abs(float(res)) < 1e-12


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("strike,q", [(90.0, 0.0), (100.0, 0.015), (115.0, 0.03)])
def test_analytical_vs_fd_greeks_parity(option_type: str, strike: float, q: float) -> None:
    ana = bsm_greeks(100.0, strike, 0.75, 0.04, 0.24, option_type, dividend_yield=q)
    fd = bsm_greeks_fd(100.0, strike, 0.75, 0.04, 0.24, option_type, dividend_yield=q)

    assert ana.delta == pytest.approx(fd.delta, rel=1e-6, abs=1e-6)
    assert ana.gamma == pytest.approx(fd.gamma, rel=1e-4, abs=1e-5)
    assert ana.vega == pytest.approx(fd.vega, rel=1e-6, abs=1e-6)
    assert ana.theta == pytest.approx(fd.theta, rel=1e-5, abs=1e-5)
    assert ana.rho == pytest.approx(fd.rho, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("strike,true_vol", [(80.0, 0.18), (100.0, 0.25), (125.0, 0.45)])
def test_implied_volatility_solvers_roundtrip(option_type: str, strike: float, true_vol: float) -> None:
    price = float(bsm_price(100.0, strike, 0.5, 0.03, true_vol, option_type, dividend_yield=0.01))
    iv_nr = implied_volatility_newton(price, 100.0, strike, 0.5, 0.03, option_type, 0.01)
    iv_br = implied_volatility_brent(price, 100.0, strike, 0.5, 0.03, option_type, 0.01)
    iv_hyb = implied_volatility(price, 100.0, strike, 0.5, 0.03, option_type, 0.01)

    assert iv_nr == pytest.approx(true_vol, abs=1e-9)
    assert iv_br == pytest.approx(true_vol, abs=1e-9)
    assert iv_hyb == pytest.approx(true_vol, abs=1e-9)


def test_implied_volatility_deep_otm_and_bounds() -> None:
    # Deep OTM with very small vol triggers tiny Vega where hybrid falls back safely to Brent.
    price = float(bsm_price(100.0, 140.0, 0.25, 0.02, 0.15, "call"))
    iv = implied_volatility(price, 100.0, 140.0, 0.25, 0.02, "call", method="newton_brent")
    assert iv == pytest.approx(0.15, abs=1e-7)

    with pytest.raises(ValueError, match="no-arbitrage bounds"):
        implied_volatility_brent(105.0, 100.0, 90.0, 1.0, 0.05, "call")


@pytest.mark.parametrize("scheme", ["full_truncation", "qe"])
def test_heston_martingale_and_feller_violation(scheme: str) -> None:
    # Feller ratio = 2 * 1.5 * 0.04 / 0.6^2 = 0.333 < 1 (strongly violates Feller condition).
    params = HestonParams(s0=100.0, v0=0.04, r=0.03, kappa=1.5, theta=0.04, xi=0.6, rho=-0.6, q=0.01)
    assert not params.satisfies_feller

    sim = simulate_heston(params, maturity=1.0, n_paths=20_000, n_steps=80, scheme=scheme, antithetic=True, seed=11)
    assert np.all(np.isfinite(sim.terminal_spot))
    assert np.all(sim.terminal_spot > 0.0)
    assert np.all(sim.terminal_variance >= 0.0)

    chk = heston_martingale_check(params, sim)
    assert chk["rel_error"] < 5e-3
    assert chk["z_score"] < 3.5

    # Reproducibility check.
    sim2 = simulate_heston(params, maturity=1.0, n_paths=20_000, n_steps=80, scheme=scheme, antithetic=True, seed=11)
    np.testing.assert_array_equal(sim.terminal_spot, sim2.terminal_spot)


def test_heston_reduces_to_bsm_at_tiny_vol_of_vol() -> None:
    sigma = 0.2
    params = HestonParams(s0=100.0, v0=sigma**2, r=0.04, kappa=2.0, theta=sigma**2, xi=1e-4, rho=-0.5)
    sim = simulate_heston(params, maturity=0.5, n_paths=30_000, n_steps=40, scheme="qe", antithetic=True, seed=99)
    mc_call = float(np.mean(np.maximum(sim.terminal_spot - 100.0, 0.0)) * math.exp(-0.04 * 0.5))
    bs_call = float(bsm_price(100.0, 100.0, 0.5, 0.04, sigma, "call"))
    assert mc_call == pytest.approx(bs_call, rel=1.5e-2)


def test_heston_iv_surface_skew_and_smile() -> None:
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    maturities = [0.25, 1.0]

    neg_params = HestonParams(s0=100.0, v0=0.04, r=0.03, kappa=2.0, theta=0.04, xi=0.5, rho=-0.75)
    neg_surf = heston_iv_surface(neg_params, strikes, maturities, n_paths=20_000, n_steps=60, scheme="qe", seed=5)
    assert neg_surf.implied_vols.shape == (2, 5)
    assert np.all(np.isfinite(neg_surf.implied_vols))
    # Negative spot-vol correlation implies downward-sloping equity skew.
    assert neg_surf.implied_vols[0, 0] > neg_surf.implied_vols[0, 2] > neg_surf.implied_vols[0, 4]
    assert neg_surf.implied_vols[1, 0] > neg_surf.implied_vols[1, 4]

    sym_params = HestonParams(s0=100.0, v0=0.04, r=0.0, kappa=2.0, theta=0.04, xi=0.6, rho=0.0)
    sym_surf = heston_iv_surface(sym_params, strikes, [0.5], n_paths=20_000, n_steps=60, scheme="qe", seed=6)
    # Zero correlation produces a smile where both wings exceed ATM IV.
    assert sym_surf.implied_vols[0, 0] > sym_surf.implied_vols[0, 2]
    assert sym_surf.implied_vols[0, 4] > sym_surf.implied_vols[0, 2]


def test_garch11_exact_gradient_matches_fd() -> None:
    true_p = GARCHParams(omega=2e-6, alpha=0.08, beta=0.87)
    sim = simulate_garch11(true_p, n_obs=500, burn_in=100, seed=3)
    eps = sim.returns - np.mean(sim.returns)

    theta = np.array([2.5e-6, 0.10, 0.82])
    _, grad = garch11_nll_and_grad(eps, *theta)
    steps = np.array([1e-9, 1e-6, 1e-6])
    fd_grad = np.empty(3)
    for i in range(3):
        tp = theta.copy()
        tm = theta.copy()
        tp[i] += steps[i]
        tm[i] -= steps[i]
        fp, _ = garch11_nll_and_grad(eps, *tp)
        fm, _ = garch11_nll_and_grad(eps, *tm)
        fd_grad[i] = (fp - fm) / (2.0 * steps[i])

    np.testing.assert_allclose(grad, fd_grad, rtol=1e-5, atol=1e-5)


def test_garch11_qmle_recovery_and_oos_comparison_no_lookahead() -> None:
    true_p = GARCHParams(omega=1.5e-6, alpha=0.09, beta=0.88, mu=0.0)
    n_train, n_test = 2500, 1000
    sim = simulate_garch11(true_p, n_obs=n_train + n_test, burn_in=300, seed=7)

    comp = compare_oos_volatility_forecasts(
        sim.returns[:n_train],
        sim.returns[n_train:],
        ewma_lambda=0.94,
        demean=True,
        true_test_variances=sim.variances[n_train:],
    )
    fit = comp.garch_fit
    assert fit.converged
    assert fit.params.persistence < 1.0
    assert fit.params.alpha == pytest.approx(true_p.alpha, abs=0.03)
    assert fit.params.beta == pytest.approx(true_p.beta, abs=0.05)

    assert comp.qlike_oracle is not None and comp.mse_oracle is not None
    assert comp.qlike_oracle["garch11"] < comp.qlike_oracle["const"]
    assert comp.qlike_oracle["garch11"] < comp.qlike_oracle["ewma"]
    assert comp.mse_oracle["garch11"] < comp.mse_oracle["const"]

    # Zero look-ahead verification: perturbing future test returns cannot alter fitted params or t=0 forecast.
    shocked_test = sim.returns[n_train:].copy()
    shocked_test[0] += 0.5
    comp_shocked = compare_oos_volatility_forecasts(
        sim.returns[:n_train], shocked_test, ewma_lambda=0.94, demean=True
    )
    assert comp_shocked.garch_fit.params == fit.params
    assert comp_shocked.garch_forecasts[0] == comp.garch_forecasts[0]
    assert comp_shocked.ewma_forecasts[0] == comp.ewma_forecasts[0]
    assert comp_shocked.const_forecasts[0] == comp.const_forecasts[0]
    assert comp_shocked.garch_forecasts[1] > comp.garch_forecasts[1]

    # QLIKE handles zero realized proxy cleanly.
    assert math.isfinite(qlike_loss(np.array([1e-4, 2e-4]), np.array([0.0, 1e-4])))

    # Standalone fit agrees with comparison wrapper fit.
    standalone = fit_garch11_qmle(sim.returns[:n_train], demean=True)
    assert standalone.params == fit.params


def test_run_benchmark_format_and_disclaimer() -> None:
    report = run_benchmark()
    assert "synthetic simulation for research only" in report.lower()
    assert "not financial or trading advice" in report.lower()
    headings = [line for line in report.splitlines() if line.startswith("#")]
    assert len(headings) >= 3
    assert all(line.startswith("### ") for line in headings)
