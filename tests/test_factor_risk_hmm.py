"""Unit tests for quant_finance_lab.factor_risk_hmm."""

from __future__ import annotations

import itertools
import sys

import numpy as np
import pytest

from quant_finance_lab import factor_risk_hmm as frh


def _brute_force_hmm(
    obs: np.ndarray, params: frh.GaussianHMMParams
) -> tuple[float, np.ndarray, np.ndarray, tuple[int, ...], float]:
    """Exact exhaustive enumeration over all K^T latent paths for small T, K."""
    x = obs[:, None] if obs.ndim == 1 else obs
    t_len = x.shape[0]
    k = params.n_states
    log_pi = np.log(params.init_probs)
    log_a = np.log(params.trans_mat)
    log_b = frh.log_gaussian_emission(x, params)

    log_probs = []
    paths = list(itertools.product(range(k), repeat=t_len))
    for path in paths:
        lp = float(log_pi[path[0]] + log_b[0, path[0]])
        for t in range(1, t_len):
            lp += float(log_a[path[t - 1], path[t]] + log_b[t, path[t]])
        log_probs.append(lp)

    log_probs_arr = np.asarray(log_probs, dtype=np.float64)
    total_ll = float(frh._logsumexp(log_probs_arr))
    probs = np.exp(log_probs_arr - total_ll)

    gamma = np.zeros((t_len, k), dtype=np.float64)
    xi_sum = np.zeros((k, k), dtype=np.float64)
    for path, p in zip(paths, probs):
        for t in range(t_len):
            gamma[t, path[t]] += p
        for t in range(t_len - 1):
            xi_sum[path[t], path[t + 1]] += p

    best_idx = int(np.argmax(log_probs_arr))
    return total_ll, gamma, xi_sum, paths[best_idx], float(log_probs_arr[best_idx])


def test_no_scipy_or_sklearn_dependency() -> None:
    assert "scipy" not in sys.modules
    assert "sklearn" not in sys.modules


def test_logsumexp_stability_and_inf() -> None:
    extreme = np.array([-1000.0, -1001.0, -1002.0])
    expected = -1000.0 + np.log(1.0 + np.exp(-1.0) + np.exp(-2.0))
    assert np.isclose(frh._logsumexp(extreme), expected, atol=1e-12)

    all_neg_inf = np.array([[-np.inf, -np.inf], [-10.0, -np.inf]])
    res = frh._logsumexp(all_neg_inf, axis=1)
    assert res[0] == -np.inf
    assert np.isclose(res[1], -10.0, atol=1e-12)


def test_forward_backward_and_viterbi_match_brute_force() -> None:
    params = frh.GaussianHMMParams(
        init_probs=np.array([0.5, 0.3, 0.2]),
        trans_mat=np.array(
            [
                [0.7, 0.2, 0.1],
                [0.15, 0.65, 0.2],
                [0.2, 0.25, 0.55],
            ]
        ),
        means=np.array([[-0.01], [0.0], [0.015]]),
        covariances=np.array([[[0.008**2]], [[0.012**2]], [[0.02**2]]]),
        cov_type="full",
    )
    obs = np.array([-0.012, -0.004, 0.002, 0.025, 0.011])

    bf_ll, bf_gamma, bf_xi_sum, bf_path, bf_viterbi_lp = _brute_force_hmm(obs, params)
    fb = frh.forward_backward(obs, params)
    log_b = frh.log_gaussian_emission(obs, params)
    fb_pure = frh._forward_backward_logspace(
        np.log(params.init_probs), np.log(params.trans_mat), log_b
    )
    vit_path, vit_lp = frh.viterbi_decode(obs, params)

    assert np.isclose(fb.log_likelihood, bf_ll, atol=1e-12)
    assert np.isclose(fb.log_likelihood, fb_pure.log_likelihood, atol=1e-12)
    np.testing.assert_allclose(fb.log_alpha, fb_pure.log_alpha, atol=1e-12)
    np.testing.assert_allclose(fb.log_beta, fb_pure.log_beta, atol=1e-12)
    np.testing.assert_allclose(fb.gamma, bf_gamma, atol=1e-12)
    np.testing.assert_allclose(fb.gamma.sum(axis=1), 1.0, atol=1e-13)
    np.testing.assert_allclose(fb.xi_sum, bf_xi_sum, atol=1e-12)
    assert np.isclose(fb.xi_sum.sum(), len(obs) - 1, atol=1e-12)
    assert tuple(vit_path.tolist()) == bf_path
    assert np.isclose(vit_lp, bf_viterbi_lp, atol=1e-12)


def test_long_sequence_log_space_no_underflow() -> None:
    series = frh.simulate_three_regime_market(n_steps=4000, seed=7)
    fb = frh.forward_backward(series.returns, series.params)
    vit_path, vit_lp = frh.viterbi_decode(series.returns, series.params)

    assert np.isfinite(fb.log_likelihood)
    assert np.all(np.isfinite(fb.gamma))
    np.testing.assert_allclose(fb.gamma.sum(axis=1), 1.0, atol=1e-12)
    assert np.isfinite(vit_lp)
    assert vit_path.shape == (4000,)


def test_em_log_likelihood_strictly_monotone_1d_and_multivariate() -> None:
    # 1D exact monotonicity
    series = frh.simulate_three_regime_market(n_steps=600, seed=19)
    fit_1d = frh.fit_gaussian_hmm(
        series.returns, 3, max_iter=80, tol=1e-10, n_init=3, min_var=1e-9, seed=5
    )
    assert fit_1d.is_monotone
    assert fit_1d.min_ll_delta >= -1e-9
    assert fit_1d.log_likelihood_history[-1] > fit_1d.log_likelihood_history[0]

    # 2D full covariance exact monotonicity
    params_2d = frh.GaussianHMMParams(
        init_probs=np.array([0.6, 0.4]),
        trans_mat=np.array([[0.94, 0.06], [0.08, 0.92]]),
        means=np.array([[0.002, 0.001], [-0.003, -0.001]]),
        covariances=np.array(
            [
                [[0.01**2, 0.5 * 0.01 * 0.008], [0.5 * 0.01 * 0.008, 0.008**2]],
                [[0.025**2, -0.4 * 0.025 * 0.02], [-0.4 * 0.025 * 0.02, 0.02**2]],
            ]
        ),
        cov_type="full",
    )
    data_2d = frh.simulate_gaussian_hmm(params_2d, n_steps=500, seed=13)
    fit_full = frh.fit_gaussian_hmm(
        data_2d.returns, 2, cov_type="full", max_iter=80, tol=1e-10, n_init=3, min_var=1e-9, seed=9
    )
    assert fit_full.is_monotone
    assert fit_full.min_ll_delta >= -1e-9

    # 2D diag covariance exact monotonicity
    fit_diag = frh.fit_gaussian_hmm(
        data_2d.returns, 2, cov_type="diag", max_iter=80, tol=1e-10, n_init=3, min_var=1e-9, seed=9
    )
    assert fit_diag.is_monotone
    assert fit_diag.min_ll_delta >= -1e-9


def test_variance_floor_prevents_singularity_on_constant_data() -> None:
    obs = np.full(60, 0.001, dtype=np.float64)
    fit = frh.fit_gaussian_hmm(obs, 2, min_var=1e-5, n_init=2, max_iter=20, seed=0)
    assert np.isfinite(fit.log_likelihood)
    for k in range(2):
        eigmin = float(np.min(np.linalg.eigvalsh(fit.params.covariances[k])))
        assert eigmin >= 1e-5 - 1e-15


def test_three_regime_recovery_and_iid_control_bic() -> None:
    series_3 = frh.simulate_three_regime_market(n_steps=2000, seed=42)
    fits_3 = {
        k: frh.fit_gaussian_hmm(
            series_3.returns, k, n_init=3, max_iter=120, tol=1e-5, min_var=1e-7, seed=42 + k
        )
        for k in (1, 2, 3)
    }
    assert min(fits_3, key=lambda k: fits_3[k].bic) == 3

    vit_path, _ = frh.viterbi_decode(series_3.returns, fits_3[3].params)
    metrics = frh.evaluate_regime_recovery(
        series_3.states, vit_path, series_3.params, fits_3[3].params
    )
    assert metrics.accuracy >= 0.78
    assert metrics.trans_mae <= 0.025
    assert fits_3[3].is_monotone

    # Moment-matched 1-regime i.i.d. control: BIC must prefer K=1.
    iid = frh.simulate_iid_control(
        n_steps=2000,
        mean=float(np.mean(series_3.returns)),
        std=float(np.std(series_3.returns)),
        seed=1042,
    )
    fits_iid = {
        k: frh.fit_gaussian_hmm(
            iid.returns, k, n_init=3, max_iter=120, tol=1e-5, min_var=1e-7, seed=100 + k
        )
        for k in (1, 2, 3)
    }
    assert min(fits_iid, key=lambda k: fits_iid[k].bic) == 1


def test_align_regimes_exact_permutation() -> None:
    true_states = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    # Relabel 0->2, 1->0, 2->1
    pred_states = np.array([2, 2, 2, 0, 0, 0, 1, 1, 1])
    aligned, perm = frh.align_regimes(true_states, pred_states, n_states=3)
    np.testing.assert_array_equal(aligned, true_states)
    assert perm == (1, 2, 0)


def test_barra_noiseless_exact_factor_recovery() -> None:
    rng = np.random.default_rng(123)
    t_len, n_assets, k = 120, 25, 4
    exposures = rng.normal(size=(n_assets, k))
    exposures[:, 0] = 1.0
    true_factors = rng.normal(0.0, 0.01, size=(t_len, k))
    returns = true_factors @ exposures.T

    model_ols = frh.fit_barra_model(returns, exposures, weighting="ols")
    np.testing.assert_allclose(model_ols.factor_returns, true_factors, atol=1e-12)
    np.testing.assert_allclose(model_ols.specific_returns, 0.0, atol=1e-12)
    assert np.isclose(model_ols.mean_r_squared, 1.0, atol=1e-12)

    w = rng.uniform(0.5, 2.0, size=n_assets)
    model_wls = frh.fit_barra_model(
        returns, exposures, weighting="wls", asset_weights=w
    )
    np.testing.assert_allclose(model_wls.factor_returns, true_factors, atol=1e-12)


def test_barra_wls_beats_ols_under_heteroskedasticity() -> None:
    rng = np.random.default_rng(321)
    t_len, n_assets, k = 400, 40, 3
    exposures = rng.normal(size=(n_assets, k))
    exposures[:, 0] = 1.0
    true_factors = rng.normal(0.0, 0.01, size=(t_len, k))
    # First 10 assets are very noisy; remaining 30 are clean.
    idio_std = np.concatenate([np.full(10, 0.08), np.full(30, 0.005)])
    eps = rng.normal(0.0, 1.0, size=(t_len, n_assets)) * idio_std[None, :]
    returns = true_factors @ exposures.T + eps

    m_ols = frh.fit_barra_model(returns, exposures, weighting="ols")
    m_wls = frh.fit_barra_model(returns, exposures, weighting="wls")
    mse_ols = float(np.mean((m_ols.factor_returns - true_factors) ** 2))
    mse_wls = float(np.mean((m_wls.factor_returns - true_factors) ** 2))
    assert mse_wls < 0.25 * mse_ols


def test_barra_exact_euler_variance_attribution_identities() -> None:
    panel = frh.simulate_factor_panel(n_days=600, n_assets=35, seed=55)
    model = frh.fit_barra_model(
        panel.returns,
        panel.exposures,
        factor_names=panel.factor_names,
        asset_names=panel.asset_names,
        weighting="wls",
    )

    # Check PSD asset covariance decomposition.
    eigvals = np.linalg.eigvalsh(model.asset_cov)
    assert float(np.min(eigvals)) > 0.0
    np.testing.assert_allclose(
        model.asset_cov,
        model.exposures @ model.factor_cov @ model.exposures.T
        + np.diag(model.specific_var),
        atol=1e-15,
    )

    # Long-only equal-weight portfolio
    w_ew = np.full(35, 1.0 / 35.0)
    attr_ew = frh.attribute_portfolio_risk(model, w_ew)
    assert attr_ew.attribution_residual < 1e-15
    assert np.isclose(attr_ew.systematic_pct + attr_ew.idiosyncratic_pct, 100.0, atol=1e-11)
    assert np.isclose(np.sum(attr_ew.factor_pct_of_systematic), 100.0, atol=1e-11)
    assert np.isclose(
        np.sum(attr_ew.factor_pct_of_total) + attr_ew.idiosyncratic_pct,
        100.0,
        atol=1e-11,
    )
    assert np.isclose(
        np.sum(attr_ew.factor_vol_contrib)
        + attr_ew.idiosyncratic_variance / attr_ew.total_vol,
        attr_ew.total_vol,
        atol=1e-13,
    )
    assert np.isclose(
        np.sum(attr_ew.asset_variance_contrib), attr_ew.total_variance, atol=1e-15
    )

    # Factor-tilted long-short portfolio (can carry negative diversifying Euler terms)
    raw_tilt = 0.8 * panel.exposures[:, 1] - 0.6 * panel.exposures[:, 3]
    raw_tilt -= np.mean(raw_tilt)
    w_ls = raw_tilt / np.sum(np.abs(raw_tilt))
    attr_ls = frh.attribute_portfolio_risk(model, w_ls)
    assert attr_ls.attribution_residual < 1e-15
    assert np.isclose(attr_ls.systematic_pct + attr_ls.idiosyncratic_pct, 100.0, atol=1e-11)
    assert np.isclose(np.sum(attr_ls.factor_pct_of_systematic), 100.0, atol=1e-11)
    assert np.isclose(
        np.sum(attr_ls.factor_pct_of_total) + attr_ls.idiosyncratic_pct,
        100.0,
        atol=1e-11,
    )

    # Zero factor-exposure portfolio (nullspace of B^T) -> 100% idiosyncratic
    _, _, vt = np.linalg.svd(panel.exposures.T, full_matrices=True)
    w_null = vt[-1]
    attr_null = frh.attribute_portfolio_risk(model, w_null)
    assert np.isclose(attr_null.systematic_pct, 0.0, atol=1e-12)
    assert np.isclose(attr_null.idiosyncratic_pct, 100.0, atol=1e-12)


def test_run_benchmark_markdown_contract() -> None:
    report = frh.run_benchmark(n_steps=600, n_days=300, n_assets=20, n_init=3, seed=42)
    assert frh.DISCLAIMER in report
    headings = [line for line in report.splitlines() if line.startswith("#")]
    assert len(headings) >= 5
    assert all(line.startswith("### ") for line in headings)
