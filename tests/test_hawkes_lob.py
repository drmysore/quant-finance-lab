"""Tests for quant_finance_lab.hawkes_lob."""

from __future__ import annotations

import numpy as np
import pytest

from quant_finance_lab.hawkes_lob import (
    DISCLAIMER,
    TORCH_AVAILABLE,
    MultivariateHawkesParams,
    UnivariateHawkesParams,
    bivariate_hawkes_loglik,
    branching_matrix,
    compute_ofi,
    evaluate_midprice_prediction,
    fit_bivariate_hawkes_mle,
    fit_univariate_hawkes_mle,
    is_stable,
    r2_score,
    roc_auc_score,
    run_benchmark,
    simulate_bivariate_hawkes,
    simulate_hawkes_lob,
    simulate_univariate_hawkes,
    spectral_radius,
    torch_bivariate_hawkes_loglik,
    univariate_hawkes_loglik,
)


def _naive_univariate_loglik(
    events: np.ndarray, horizon: float, mu: float, alpha: float, beta: float
) -> float:
    """O(N^2) reference log-likelihood for univariate exponential Hawkes."""
    log_sum = 0.0
    for i, t_i in enumerate(events):
        lam = mu
        if i > 0:
            lam += float(np.sum(alpha * np.exp(-beta * (t_i - events[:i]))))
        log_sum += float(np.log(lam))
    integral = mu * horizon + float(
        np.sum((alpha / beta) * (1.0 - np.exp(-beta * (horizon - events))))
    )
    return log_sum - integral


def _naive_bivariate_loglik(
    events: np.ndarray,
    event_types: np.ndarray,
    horizon: float,
    mu: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> float:
    """O(N^2) reference log-likelihood for bivariate exponential Hawkes."""
    dim = mu.size
    log_sum = 0.0
    for k, (t_k, c_k) in enumerate(zip(events, event_types)):
        lam = float(mu[c_k])
        for j in range(k):
            c_j = int(event_types[j])
            lam += float(alpha[c_k, c_j] * np.exp(-beta[c_k, c_j] * (t_k - events[j])))
        log_sum += float(np.log(lam))
    integral = float(horizon * np.sum(mu))
    for t_j, c_j in zip(events, event_types):
        for m in range(dim):
            integral += float(
                (alpha[m, c_j] / beta[m, c_j])
                * (1.0 - np.exp(-beta[m, c_j] * (horizon - t_j)))
            )
    return log_sum - integral


def test_stability_and_branching_matrix() -> None:
    u_stable = UnivariateHawkesParams(mu=0.5, alpha=0.8, beta=2.0)
    assert u_stable.branching_ratio == pytest.approx(0.4)
    assert u_stable.is_stable
    assert u_stable.stationary_intensity == pytest.approx(0.5 / 0.6)

    u_unstable = UnivariateHawkesParams(mu=0.5, alpha=2.0, beta=2.0)
    assert not u_unstable.is_stable
    assert np.isinf(u_unstable.stationary_intensity)

    alpha = np.array([[1.2, 0.3], [0.5, 0.9]])
    beta = np.array([[2.0, 1.5], [2.5, 3.0]])
    k = branching_matrix(alpha, beta)
    np.testing.assert_allclose(k, alpha / beta)
    expected_rho = float(np.max(np.abs(np.linalg.eigvals(alpha / beta))))
    assert spectral_radius(alpha, beta) == pytest.approx(expected_rho)
    assert is_stable(alpha, beta) == (expected_rho < 1.0)

    with pytest.raises(ValueError, match="Unstable"):
        simulate_univariate_hawkes(0.5, 2.5, 2.0, horizon=10.0, rng=0)
    with pytest.raises(ValueError, match="Unstable"):
        simulate_bivariate_hawkes(
            np.array([0.5, 0.5]),
            np.array([[2.0, 1.0], [1.0, 2.0]]),
            beta=2.0,
            horizon=10.0,
            rng=0,
        )


def test_ogata_simulator_stationary_rates_and_determinism() -> None:
    u_events_a = simulate_univariate_hawkes(0.8, 1.0, 2.0, horizon=1000.0, rng=7)
    u_events_b = simulate_univariate_hawkes(0.8, 1.0, 2.0, horizon=1000.0, rng=7)
    np.testing.assert_array_equal(u_events_a, u_events_b)
    assert np.all(np.diff(u_events_a) >= 0.0)
    assert u_events_a[0] >= 0.0 and u_events_a[-1] <= 1000.0
    emp_rate = u_events_a.size / 1000.0
    theo_rate = 0.8 / (1.0 - 0.5)
    assert abs(emp_rate - theo_rate) / theo_rate < 0.15

    mu = np.array([0.7, 0.5])
    alpha = np.array([[1.2, 0.4], [0.2, 1.0]])
    beta = 3.0
    params = MultivariateHawkesParams(mu=mu, alpha=alpha, beta=beta)
    events, types = simulate_bivariate_hawkes(mu, alpha, beta, horizon=1200.0, rng=11)
    assert np.all(np.diff(events) >= 0.0)
    assert events[0] >= 0.0 and events[-1] <= 1200.0
    theo = params.stationary_intensity
    for m in range(2):
        emp = float(np.sum(types == m)) / 1200.0
        assert abs(emp - theo[m]) / theo[m] < 0.15


def test_recursive_loglik_matches_naive_and_gradients() -> None:
    # Univariate exact log-likelihood and gradient check.
    horizon = 40.0
    u_events = simulate_univariate_hawkes(0.8, 1.0, 2.2, horizon=horizon, rng=3)
    ll_fast, grad = univariate_hawkes_loglik(
        u_events, horizon, 0.9, 1.1, 2.0, return_grad=True
    )
    ll_naive = _naive_univariate_loglik(u_events, horizon, 0.9, 1.1, 2.0)
    assert ll_fast == pytest.approx(ll_naive, rel=1e-11, abs=1e-11)

    eps = 1e-6
    p0 = np.array([0.9, 1.1, 2.0])
    fd = np.zeros(3)
    for i in range(3):
        dp = np.zeros(3)
        dp[i] = eps
        f_plus = univariate_hawkes_loglik(u_events, horizon, *(p0 + dp))
        f_minus = univariate_hawkes_loglik(u_events, horizon, *(p0 - dp))
        fd[i] = (f_plus - f_minus) / (2.0 * eps)
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-5)

    # Empty event sequence edge case.
    empty_ll = univariate_hawkes_loglik(np.array([]), 10.0, 0.5, 0.2, 1.0)
    assert empty_ll == pytest.approx(-5.0)

    # Bivariate exact log-likelihood with full asymmetric beta matrix.
    mu = np.array([0.6, 0.7])
    alpha = np.array([[1.0, 0.3], [0.4, 0.8]])
    beta = np.array([[2.5, 1.8], [2.1, 2.9]])
    events, types = simulate_bivariate_hawkes(mu, alpha, beta, horizon=35.0, rng=5)
    b_ll_fast, (g_mu, g_a, g_b) = bivariate_hawkes_loglik(
        events, types, 35.0, mu, alpha, beta, return_grad=True
    )
    b_ll_naive = _naive_bivariate_loglik(events, types, 35.0, mu, alpha, beta)
    assert b_ll_fast == pytest.approx(b_ll_naive, rel=1e-11, abs=1e-11)

    for i in range(2):
        dm = np.zeros(2)
        dm[i] = eps
        f_p = bivariate_hawkes_loglik(events, types, 35.0, mu + dm, alpha, beta)
        f_m = bivariate_hawkes_loglik(events, types, 35.0, mu - dm, alpha, beta)
        assert g_mu[i] == pytest.approx((f_p - f_m) / (2 * eps), rel=1e-5, abs=1e-5)
    for i in range(2):
        for j in range(2):
            da = np.zeros((2, 2))
            da[i, j] = eps
            f_p = bivariate_hawkes_loglik(events, types, 35.0, mu, alpha + da, beta)
            f_m = bivariate_hawkes_loglik(events, types, 35.0, mu, alpha - da, beta)
            assert g_a[i, j] == pytest.approx((f_p - f_m) / (2 * eps), rel=1e-5, abs=1e-5)
            f_pb = bivariate_hawkes_loglik(events, types, 35.0, mu, alpha, beta + da)
            f_mb = bivariate_hawkes_loglik(events, types, 35.0, mu, alpha, beta - da)
            assert g_b[i, j] == pytest.approx((f_pb - f_mb) / (2 * eps), rel=1e-5, abs=1e-5)

    # Empty bivariate event sequence edge case.
    b_empty = bivariate_hawkes_loglik(
        np.array([]), np.array([], dtype=np.int64), 10.0, mu, alpha, beta
    )
    assert b_empty == pytest.approx(-10.0 * np.sum(mu))


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch optional dependency missing")
def test_torch_bivariate_loglik_autograd_matches_numpy() -> None:
    import torch

    mu = np.array([0.6, 0.7])
    alpha = np.array([[1.0, 0.3], [0.4, 0.8]])
    beta = np.array([[2.5, 1.8], [2.1, 2.9]])
    events, types = simulate_bivariate_hawkes(mu, alpha, beta, horizon=20.0, rng=19)

    ll_np, (g_mu, g_a, g_b) = bivariate_hawkes_loglik(
        events, types, 20.0, mu, alpha, beta, return_grad=True
    )

    mu_t = torch.tensor(mu, dtype=torch.float64, requires_grad=True)
    alpha_t = torch.tensor(alpha, dtype=torch.float64, requires_grad=True)
    beta_t = torch.tensor(beta, dtype=torch.float64, requires_grad=True)
    ll_t = torch_bivariate_hawkes_loglik(events, types, 20.0, mu_t, alpha_t, beta_t)
    ll_t.backward()

    assert float(ll_t.detach()) == pytest.approx(ll_np, rel=1e-11, abs=1e-11)
    np.testing.assert_allclose(mu_t.grad.numpy(), g_mu, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(alpha_t.grad.numpy(), g_a, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(beta_t.grad.numpy(), g_b, rtol=1e-10, atol=1e-10)


def test_mle_parameter_recovery_univariate_and_bivariate() -> None:
    # Univariate recovery.
    u_horizon = 1500.0
    u_events = simulate_univariate_hawkes(0.9, 1.5, 2.5, horizon=u_horizon, rng=42)
    u_fit = fit_univariate_hawkes_mle(u_events, u_horizon)
    u_ll_true = univariate_hawkes_loglik(u_events, u_horizon, 0.9, 1.5, 2.5)
    assert u_fit.converged
    assert u_fit.is_stable
    assert u_fit.log_likelihood >= u_ll_true - 1e-6
    assert abs(float(u_fit.mu) - 0.9) < 0.15
    assert abs(float(u_fit.alpha) - 1.5) < 0.30
    assert abs(float(u_fit.beta) - 2.5) < 0.45
    assert abs(u_fit.spectral_radius - 0.6) < 0.08

    # Bivariate recovery (shared decay beta).
    b_horizon = 1000.0
    mu = np.array([0.8, 0.8])
    alpha = np.array([[1.6, 0.4], [0.4, 1.6]])
    beta = 3.2
    events, types = simulate_bivariate_hawkes(mu, alpha, beta, horizon=b_horizon, rng=43)
    b_fit = fit_bivariate_hawkes_mle(events, types, b_horizon, shared_beta=True, n_starts=2)
    b_ll_true = bivariate_hawkes_loglik(events, types, b_horizon, mu, alpha, beta)
    assert b_fit.is_stable
    assert b_fit.log_likelihood >= b_ll_true - 1e-5
    np.testing.assert_allclose(b_fit.mu, mu, atol=0.25)
    np.testing.assert_allclose(b_fit.alpha, alpha, atol=0.55)
    assert abs(float(np.mean(b_fit.beta)) - beta) < 0.85
    assert abs(b_fit.spectral_radius - spectral_radius(alpha, beta)) < 0.12


def test_compute_ofi_exact_cont_kukanov_stoikov() -> None:
    bid_prices = np.array([[100.00, 99.99], [100.00, 99.99], [100.01, 100.00], [100.00, 99.99]])
    bid_sizes = np.array([[10.0, 20.0], [14.0, 20.0], [8.0, 14.0], [12.0, 20.0]])
    ask_prices = np.array([[100.01, 100.02], [100.01, 100.02], [100.02, 100.03], [100.01, 100.02]])
    ask_sizes = np.array([[12.0, 18.0], [9.0, 18.0], [15.0, 10.0], [11.0, 18.0]])

    ofi_l1, ofi_ml = compute_ofi(bid_prices, bid_sizes, ask_prices, ask_sizes)
    # t=0: 0
    # t=1: bid unchanged (14-10=+4), ask unchanged (9-12=-3) -> 4 - (-3) = +7
    # t=2: bid up (+8), ask up (-9) -> 8 - (-9) = +17
    # t=3: bid down (-8), ask down (+11) -> -8 - 11 = -19
    np.testing.assert_allclose(ofi_l1, [0.0, 7.0, 17.0, -19.0])
    assert ofi_ml.shape == (4,)


def test_lob_invariants_and_oos_prediction() -> None:
    lob = simulate_hawkes_lob(horizon=800.0, n_levels=5, rng=123)
    assert np.all(lob.ask_prices[:, 0] > lob.bid_prices[:, 0])
    assert np.all(np.diff(lob.bid_prices, axis=1) < 0.0)
    assert np.all(np.diff(lob.ask_prices, axis=1) > 0.0)
    assert np.all(lob.bid_sizes > 0.0)
    assert np.all(lob.ask_sizes > 0.0)
    assert np.all((lob.obi_l1 >= -1.0) & (lob.obi_l1 <= 1.0))
    assert np.all((lob.obi_ml >= -1.0) & (lob.obi_ml <= 1.0))
    assert np.all(
        (lob.microprice >= lob.bid_prices[:, 0] - 1e-12)
        & (lob.microprice <= lob.ask_prices[:, 0] + 1e-12)
    )

    ev = evaluate_midprice_prediction(lob, horizon_events=5)
    assert ev.purge_gap >= max(ev.horizon_events, lob.ofi_window)
    assert ev.baseline_auc == pytest.approx(0.5)
    assert 0.0 <= ev.logistic_auc <= 1.0
    assert 0.0 <= ev.logistic_brier <= 1.0
    assert np.isfinite(ev.ridge_r2_vs_mean)
    assert np.isfinite(ev.ridge_r2_vs_zero)

    # Metrics sanity checks.
    assert roc_auc_score(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert roc_auc_score(np.array([0, 0, 1, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    assert r2_score(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)


def test_run_benchmark_format_and_disclaimer() -> None:
    report = run_benchmark(seed=42)
    assert DISCLAIMER in report
    headings = [line for line in report.splitlines() if line.startswith("#")]
    assert len(headings) >= 3
    assert all(line.startswith("### ") for line in headings)
    assert "Logit AUC" in report
    assert "Ridge R²" in report
