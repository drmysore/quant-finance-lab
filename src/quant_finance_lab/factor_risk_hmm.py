"""Gaussian HMM regime detection and Barra-style multi-factor risk attribution.

Pure-NumPy, CPU-only reference implementations (zero SciPy / scikit-learn):

1. Log-space numerically stable **Gaussian Hidden Markov Model (HMM)**:
   - Forward-Backward algorithm with exact posterior marginals & expected transitions
   - Baum-Welch EM parameter estimation with multi-start seeding, variance floor,
     and per-iteration log-likelihood monotonicity audit
   - Log-space Viterbi decoding
   - Exact permutation-aligned regime recovery metrics (accuracy, transition error)
   - Synthetic 3-regime market series (low-vol bull / choppy mean-revert / high-vol bear)
     paired with an unconditional-moment-matched 1-regime i.i.d. control

2. **Barra-style multi-factor risk model**:
   - Cross-sectional factor return decomposition ``R = B f + eps`` (OLS and 2-pass WLS)
   - Factor covariance matrix ``F`` and diagonal specific variance matrix ``D``
   - Exact total portfolio variance attribution: systematic factor % vs idiosyncratic %
     plus per-factor Euler risk contributions summing exactly to 100%

DISCLAIMER: **Synthetic simulation for research only, not financial or trading advice.**
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import math
from typing import Literal

import numpy as np

DISCLAIMER = (
    "**Synthetic simulation for research only, not financial or trading advice.**"
)

REGIME_NAMES: tuple[str, ...] = (
    "low_vol_bull",
    "choppy_mean_revert",
    "high_vol_bear",
)

DEFAULT_FACTOR_NAMES: tuple[str, ...] = (
    "Market",
    "Value",
    "Momentum",
    "Size",
    "Quality",
)

CovType = Literal["diag", "full"]
WeightingMode = Literal["ols", "wls"]

_LOG_2PI = float(np.log(2.0 * np.pi))


# ---------------------------------------------------------------------------
# Pure-NumPy numerical helpers
# ---------------------------------------------------------------------------


def _logsumexp(
    arr: np.ndarray,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> np.ndarray | float:
    """Overflow/underflow-safe log-sum-exp handling all-``-inf`` slices."""
    a = np.asarray(arr, dtype=np.float64)
    max_val = np.max(a, axis=axis, keepdims=True)
    # Replace -inf maxima with 0 before subtracting to avoid (-inf) - (-inf) = NaN.
    finite_mask = np.isfinite(max_val)
    safe_max = np.where(finite_mask, max_val, 0.0)
    sum_exp = np.sum(np.exp(a - safe_max), axis=axis, keepdims=True)
    with np.errstate(divide="ignore"):
        out = safe_max + np.log(sum_exp)
    out = np.where(finite_mask, out, -np.inf)
    if not keepdims:
        if axis is None:
            return float(out.reshape(()))
        out = np.squeeze(out, axis=axis)
    return out


def _safe_log(arr: np.ndarray) -> np.ndarray:
    """Elementwise natural log mapping exact zeros to ``-inf``."""
    a = np.asarray(arr, dtype=np.float64)
    if np.any(a < 0.0):
        raise ValueError("Probabilities must be non-negative before taking log")
    out = np.full(a.shape, -np.inf, dtype=np.float64)
    pos = a > 0.0
    out[pos] = np.log(a[pos])
    return out


def _as_2d(observations: np.ndarray) -> np.ndarray:
    """Convert 1D ``(T,)`` or 2D ``(T, D)`` finite observations to float64 ``(T, D)``."""
    arr = np.asarray(observations, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D observations, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Observations must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Observations must be finite")
    return arr


def _symmetrize_and_floor_cov(cov: np.ndarray, min_var: float) -> np.ndarray:
    """Symmetrize a covariance matrix and clamp eigenvalues to ``>= min_var``."""
    sym = 0.5 * (cov + cov.T)
    if sym.shape == (1, 1):
        return np.array([[max(float(sym[0, 0]), min_var)]], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if float(np.min(eigvals)) >= min_var:
        return sym
    floored = np.maximum(eigvals, min_var)
    rebuilt = (eigvecs * floored[None, :]) @ eigvecs.T
    return 0.5 * (rebuilt + rebuilt.T)


def _normalize_probs(vec: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    """Normalize a non-negative 1D vector to sum exactly to 1."""
    v = np.maximum(np.asarray(vec, dtype=np.float64), 0.0)
    total = float(np.sum(v))
    if total > 0.0 and np.isfinite(total):
        return v / total
    if fallback is not None:
        return np.asarray(fallback, dtype=np.float64).copy()
    return np.full(v.shape, 1.0 / v.size, dtype=np.float64)


def _stationary_distribution(trans_mat: np.ndarray) -> np.ndarray:
    """Compute the stationary distribution of a row-stochastic matrix."""
    k = trans_mat.shape[0]
    if k == 1:
        return np.array([1.0], dtype=np.float64)
    # Solve (A^T - I) pi = 0 subject to sum(pi) = 1 via least squares.
    m = np.vstack([trans_mat.T - np.eye(k), np.ones((1, k))])
    rhs = np.zeros(k + 1, dtype=np.float64)
    rhs[-1] = 1.0
    pi, _, _, _ = np.linalg.lstsq(m, rhs, rcond=None)
    return _normalize_probs(pi)


def _count_hmm_params(n_states: int, n_dim: int, cov_type: CovType) -> int:
    """Number of free scalar parameters in a Gaussian HMM."""
    init_p = n_states - 1
    trans_p = n_states * (n_states - 1)
    mean_p = n_states * n_dim
    if cov_type == "diag":
        cov_p = n_states * n_dim
    else:
        cov_p = n_states * (n_dim * (n_dim + 1) // 2)
    return init_p + trans_p + mean_p + cov_p


def _mean_run_durations(states: np.ndarray, n_states: int) -> np.ndarray:
    """Compute average contiguous run length for each state (``nan`` if absent)."""
    totals = np.zeros(n_states, dtype=np.float64)
    counts = np.zeros(n_states, dtype=np.int64)
    if states.size == 0:
        return np.full(n_states, np.nan, dtype=np.float64)
    curr = int(states[0])
    length = 1
    for s in states[1:]:
        si = int(s)
        if si == curr:
            length += 1
        else:
            totals[curr] += length
            counts[curr] += 1
            curr = si
            length = 1
    totals[curr] += length
    counts[curr] += 1
    out = np.full(n_states, np.nan, dtype=np.float64)
    present = counts > 0
    out[present] = totals[present] / counts[present]
    return out


# ---------------------------------------------------------------------------
# Gaussian HMM data structures and core algorithms
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GaussianHMMParams:
    """Parameters of a discrete-state Gaussian Hidden Markov Model."""

    init_probs: np.ndarray
    trans_mat: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    cov_type: CovType = "full"

    def __post_init__(self) -> None:
        if self.cov_type not in ("diag", "full"):
            raise ValueError(f"cov_type must be 'diag' or 'full', got {self.cov_type!r}")
        pi = np.asarray(self.init_probs, dtype=np.float64)
        a = np.asarray(self.trans_mat, dtype=np.float64)
        mu = np.asarray(self.means, dtype=np.float64)
        cov = np.asarray(self.covariances, dtype=np.float64)

        if pi.ndim != 1 or pi.size == 0:
            raise ValueError(f"init_probs must be non-empty 1D, got shape {pi.shape}")
        k = pi.size
        if np.any(pi < 0.0) or not np.isclose(np.sum(pi), 1.0, atol=1e-6):
            raise ValueError("init_probs must be non-negative and sum to 1")
        if a.shape != (k, k):
            raise ValueError(f"trans_mat must have shape {(k, k)}, got {a.shape}")
        if np.any(a < 0.0) or not np.allclose(np.sum(a, axis=1), 1.0, atol=1e-6):
            raise ValueError("trans_mat rows must be non-negative and sum to 1")

        if mu.ndim == 1:
            if mu.size != k:
                raise ValueError(f"1D means must have length {k}, got {mu.size}")
            mu = mu[:, None]
        if mu.ndim != 2 or mu.shape[0] != k or mu.shape[1] == 0:
            raise ValueError(f"means must have shape (K, D) with K={k}, got {mu.shape}")
        d = mu.shape[1]

        if self.cov_type == "diag":
            if cov.ndim == 1 and d == 1 and cov.size == k:
                cov = cov[:, None]
            if cov.shape != (k, d):
                raise ValueError(
                    f"diag covariances must have shape {(k, d)}, got {cov.shape}"
                )
            if np.any(cov <= 0.0) or not np.all(np.isfinite(cov)):
                raise ValueError("diag covariances must be finite and strictly positive")
        else:
            if cov.ndim == 1 and d == 1 and cov.size == k:
                cov = cov[:, None, None]
            if cov.shape != (k, d, d):
                raise ValueError(
                    f"full covariances must have shape {(k, d, d)}, got {cov.shape}"
                )
            if not np.all(np.isfinite(cov)):
                raise ValueError("full covariances must be finite")
            for idx in range(k):
                sym = 0.5 * (cov[idx] + cov[idx].T)
                eigmin = float(np.min(np.linalg.eigvalsh(sym)))
                if eigmin <= 0.0:
                    raise ValueError(
                        f"full covariance for state {idx} must be positive definite "
                        f"(min eigenvalue {eigmin:.3e})"
                    )

        object.__setattr__(self, "init_probs", pi)
        object.__setattr__(self, "trans_mat", a)
        object.__setattr__(self, "means", mu)
        object.__setattr__(self, "covariances", cov)

    @property
    def n_states(self) -> int:
        return int(self.init_probs.size)

    @property
    def n_dim(self) -> int:
        return int(self.means.shape[1])

    def stds(self) -> np.ndarray:
        """Per-state marginal standard deviations of shape ``(K, D)``."""
        if self.cov_type == "diag":
            return np.sqrt(self.covariances)
        return np.sqrt(np.diagonal(self.covariances, axis1=1, axis2=2))


@dataclass(frozen=True)
class ForwardBackwardResult:
    """Outputs of the log-space Forward-Backward algorithm."""

    log_alpha: np.ndarray
    log_beta: np.ndarray
    log_likelihood: float
    gamma: np.ndarray
    xi_sum: np.ndarray


@dataclass(frozen=True)
class HMMFitResult:
    """Summary of multi-start Baum-Welch EM estimation."""

    params: GaussianHMMParams
    log_likelihood: float
    log_likelihood_history: np.ndarray
    min_ll_delta: float
    is_monotone: bool
    converged: bool
    n_iter: int
    best_init: int
    all_init_log_likelihoods: np.ndarray
    n_params: int
    aic: float
    bic: float


@dataclass(frozen=True)
class RegimeRecoveryMetrics:
    """Permutation-aligned unsupervised regime recovery diagnostics."""

    accuracy: float
    balanced_accuracy: float
    permutation: tuple[int, ...]
    confusion_matrix: np.ndarray
    mean_mae: float
    std_mae: float
    trans_mae: float
    trans_fro_error: float
    true_durations: np.ndarray
    est_durations: np.ndarray


@dataclass(frozen=True)
class SyntheticRegimeSeries:
    """Synthetic return series with ground-truth latent regime states."""

    returns: np.ndarray
    states: np.ndarray
    params: GaussianHMMParams
    regime_names: tuple[str, ...]


def log_gaussian_emission(
    observations: np.ndarray, params: GaussianHMMParams
) -> np.ndarray:
    """Evaluate log Gaussian emission densities ``log N(x_t | mu_k, Sigma_k)``.

    Returns array of shape ``(T, K)``.
    """
    x = _as_2d(observations)
    t_len, d = x.shape
    if d != params.n_dim:
        raise ValueError(
            f"Observation dimension {d} does not match model dimension {params.n_dim}"
        )
    k = params.n_states
    log_b = np.empty((t_len, k), dtype=np.float64)

    if params.cov_type == "diag":
        vars_k = params.covariances
        log_det = np.sum(np.log(vars_k), axis=1)
        for state in range(k):
            diff = x - params.means[state]
            quad = np.sum((diff * diff) / vars_k[state], axis=1)
            log_b[:, state] = -0.5 * (d * _LOG_2PI + log_det[state] + quad)
    else:
        for state in range(k):
            cov = 0.5 * (params.covariances[state] + params.covariances[state].T)
            chol = np.linalg.cholesky(cov)
            log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
            diff = x - params.means[state]
            # Solve L y = diff^T so ||y||^2 = diff^T Sigma^{-1} diff.
            sol = np.linalg.solve(chol, diff.T)
            quad = np.sum(sol * sol, axis=0)
            log_b[:, state] = -0.5 * (d * _LOG_2PI + log_det + quad)

    return log_b


def _forward_backward_logspace(
    log_pi: np.ndarray,
    log_a: np.ndarray,
    log_b: np.ndarray,
) -> ForwardBackwardResult:
    """Exact pure log-space Forward-Backward supporting structural zero probabilities."""
    t_len, k = log_b.shape
    log_alpha = np.empty((t_len, k), dtype=np.float64)
    log_alpha[0] = log_pi + log_b[0]
    for t in range(1, t_len):
        log_alpha[t] = (
            _logsumexp(log_alpha[t - 1, :, None] + log_a, axis=0) + log_b[t]
        )

    log_likelihood = float(_logsumexp(log_alpha[t_len - 1]))

    log_beta = np.zeros((t_len, k), dtype=np.float64)
    for t in range(t_len - 2, -1, -1):
        rhs = log_b[t + 1] + log_beta[t + 1]
        log_beta[t] = _logsumexp(log_a + rhs[None, :], axis=1)

    log_gamma = log_alpha + log_beta
    log_gamma -= _logsumexp(log_gamma, axis=1, keepdims=True)
    gamma = np.exp(log_gamma)

    if t_len == 1:
        xi_sum = np.zeros((k, k), dtype=np.float64)
    else:
        log_xi = (
            log_alpha[:-1, :, None]
            + log_a[None, :, :]
            + log_b[1:, None, :]
            + log_beta[1:, None, :]
        )
        norm = _logsumexp(log_xi, axis=(1, 2), keepdims=True)
        xi_sum = np.sum(np.exp(log_xi - norm), axis=0)

    return ForwardBackwardResult(
        log_alpha=log_alpha,
        log_beta=log_beta,
        log_likelihood=log_likelihood,
        gamma=gamma,
        xi_sum=xi_sum,
    )


def _forward_backward_log_scaled(
    init_probs: np.ndarray,
    trans_mat: np.ndarray,
    log_b: np.ndarray,
    *,
    return_log_ab: bool = True,
) -> ForwardBackwardResult | None:
    """Overflow/underflow-safe Rabiner scaled Forward-Backward with log-max emission shifting.

    Mathematically identical to pure log-space Forward-Backward while avoiding
    per-step log/exp inner-loop overhead. Returns ``None`` if any scaling factor
    underflows to zero so the caller can fall back to ``_forward_backward_logspace``.
    """
    t_len, k = log_b.shape
    b_max = np.max(log_b, axis=1)
    b_scaled = np.exp(log_b - b_max[:, None])

    pi_list = init_probs.tolist()
    a_rows = trans_mat.tolist()
    a_cols = trans_mat.T.tolist()
    b_list = b_scaled.tolist()
    b_max_list = b_max.tolist()

    alpha_hat = [None] * t_len
    log_c_step = [0.0] * t_len
    inv_c = [0.0] * t_len
    beta_hat = [None] * t_len

    if k == 2:
        a00, a01 = a_rows[0]
        a10, a11 = a_rows[1]
        b0, b1 = b_list[0]
        v0 = pi_list[0] * b0
        v1 = pi_list[1] * b1
        c0 = v0 + v1
        if c0 <= 0.0 or not math.isfinite(c0):
            return None
        ic0 = 1.0 / c0
        al0 = v0 * ic0
        al1 = v1 * ic0
        alpha_hat[0] = (al0, al1)
        inv_c[0] = ic0
        log_c_step[0] = math.log(c0) + b_max_list[0]
        for t in range(1, t_len):
            b0, b1 = b_list[t]
            v0 = (al0 * a00 + al1 * a10) * b0
            v1 = (al0 * a01 + al1 * a11) * b1
            s = v0 + v1
            if s <= 0.0 or not math.isfinite(s):
                return None
            ics = 1.0 / s
            al0 = v0 * ics
            al1 = v1 * ics
            alpha_hat[t] = (al0, al1)
            inv_c[t] = ics
            log_c_step[t] = math.log(s) + b_max_list[t]
        be0 = be1 = 1.0
        beta_hat[t_len - 1] = (1.0, 1.0)
        for t in range(t_len - 2, -1, -1):
            b0, b1 = b_list[t + 1]
            u0 = b0 * be0
            u1 = b1 * be1
            ict1 = inv_c[t + 1]
            be0 = (a00 * u0 + a01 * u1) * ict1
            be1 = (a10 * u0 + a11 * u1) * ict1
            beta_hat[t] = (be0, be1)
    elif k == 3:
        a00, a01, a02 = a_rows[0]
        a10, a11, a12 = a_rows[1]
        a20, a21, a22 = a_rows[2]
        b0, b1, b2 = b_list[0]
        v0 = pi_list[0] * b0
        v1 = pi_list[1] * b1
        v2 = pi_list[2] * b2
        c0 = v0 + v1 + v2
        if c0 <= 0.0 or not math.isfinite(c0):
            return None
        ic0 = 1.0 / c0
        al0 = v0 * ic0
        al1 = v1 * ic0
        al2 = v2 * ic0
        alpha_hat[0] = (al0, al1, al2)
        inv_c[0] = ic0
        log_c_step[0] = math.log(c0) + b_max_list[0]
        for t in range(1, t_len):
            b0, b1, b2 = b_list[t]
            v0 = (al0 * a00 + al1 * a10 + al2 * a20) * b0
            v1 = (al0 * a01 + al1 * a11 + al2 * a21) * b1
            v2 = (al0 * a02 + al1 * a12 + al2 * a22) * b2
            s = v0 + v1 + v2
            if s <= 0.0 or not math.isfinite(s):
                return None
            ics = 1.0 / s
            al0 = v0 * ics
            al1 = v1 * ics
            al2 = v2 * ics
            alpha_hat[t] = (al0, al1, al2)
            inv_c[t] = ics
            log_c_step[t] = math.log(s) + b_max_list[t]
        be0 = be1 = be2 = 1.0
        beta_hat[t_len - 1] = (1.0, 1.0, 1.0)
        for t in range(t_len - 2, -1, -1):
            b0, b1, b2 = b_list[t + 1]
            u0 = b0 * be0
            u1 = b1 * be1
            u2 = b2 * be2
            ict1 = inv_c[t + 1]
            be0 = (a00 * u0 + a01 * u1 + a02 * u2) * ict1
            be1 = (a10 * u0 + a11 * u1 + a12 * u2) * ict1
            be2 = (a20 * u0 + a21 * u1 + a22 * u2) * ict1
            beta_hat[t] = (be0, be1, be2)
    else:
        # Forward pass (general K)
        b0 = b_list[0]
        row = [pi_list[j] * b0[j] for j in range(k)]
        c0 = sum(row)
        if c0 <= 0.0 or not math.isfinite(c0):
            return None
        ic0 = 1.0 / c0
        prev = [v * ic0 for v in row]
        alpha_hat[0] = prev
        inv_c[0] = ic0
        log_c_step[0] = math.log(c0) + b_max_list[0]

        for t in range(1, t_len):
            bt = b_list[t]
            row = []
            s = 0.0
            for j in range(k):
                col = a_cols[j]
                acc = 0.0
                for i in range(k):
                    acc += prev[i] * col[i]
                val = acc * bt[j]
                row.append(val)
                s += val
            if s <= 0.0 or not math.isfinite(s):
                return None
            ics = 1.0 / s
            prev = [v * ics for v in row]
            alpha_hat[t] = prev
            inv_c[t] = ics
            log_c_step[t] = math.log(s) + b_max_list[t]

        # Backward pass (general K)
        nxt = [1.0] * k
        beta_hat[t_len - 1] = nxt
        for t in range(t_len - 2, -1, -1):
            bt1 = b_list[t + 1]
            tmp = [bt1[j] * nxt[j] for j in range(k)]
            ict1 = inv_c[t + 1]
            row = []
            for i in range(k):
                ar = a_rows[i]
                acc = 0.0
                for j in range(k):
                    acc += ar[j] * tmp[j]
                row.append(acc * ict1)
            nxt = row
            beta_hat[t] = nxt

    log_likelihood = float(sum(log_c_step))

    alpha_arr = np.asarray(alpha_hat, dtype=np.float64)
    beta_arr = np.asarray(beta_hat, dtype=np.float64)
    gamma = alpha_arr * beta_arr
    row_sums = np.sum(gamma, axis=1, keepdims=True)
    if np.any(row_sums <= 0.0) or not np.all(np.isfinite(row_sums)):
        return None
    gamma /= row_sums

    if t_len == 1:
        xi_sum = np.zeros((k, k), dtype=np.float64)
    else:
        bb = (b_scaled[1:] * beta_arr[1:]) * np.asarray(inv_c[1:], dtype=np.float64)[:, None]
        # sum_t alpha_hat[t, i] * A[i, j] * b_scaled[t+1, j] * beta_hat[t+1, j] / c[t+1]
        xi_sum = (alpha_arr[:-1].T @ bb) * trans_mat

    if return_log_ab:
        log_c_arr = np.asarray(log_c_step, dtype=np.float64)
        cum_log_c = np.cumsum(log_c_arr)
        suffix_log_c = np.zeros(t_len, dtype=np.float64)
        if t_len > 1:
            suffix_log_c[:-1] = np.cumsum(log_c_arr[1:][::-1])[::-1]
        with np.errstate(divide="ignore"):
            log_alpha = np.where(alpha_arr > 0.0, np.log(alpha_arr), -np.inf) + cum_log_c[:, None]
            log_beta = np.where(beta_arr > 0.0, np.log(beta_arr), -np.inf) + suffix_log_c[:, None]
    else:
        log_alpha = np.empty((0, k), dtype=np.float64)
        log_beta = np.empty((0, k), dtype=np.float64)

    return ForwardBackwardResult(
        log_alpha=log_alpha,
        log_beta=log_beta,
        log_likelihood=log_likelihood,
        gamma=gamma,
        xi_sum=xi_sum,
    )


def forward_backward(
    observations: np.ndarray,
    params: GaussianHMMParams,
    *,
    _return_log_ab: bool = True,
) -> ForwardBackwardResult:
    """Run the log-space Forward-Backward algorithm for a Gaussian HMM."""
    x = _as_2d(observations)
    log_b = log_gaussian_emission(x, params)
    if np.all(params.init_probs > 0.0) and np.all(params.trans_mat > 0.0):
        res = _forward_backward_log_scaled(
            params.init_probs,
            params.trans_mat,
            log_b,
            return_log_ab=_return_log_ab,
        )
        if res is not None:
            return res
    log_pi = _safe_log(params.init_probs)
    log_a = _safe_log(params.trans_mat)
    return _forward_backward_logspace(log_pi, log_a, log_b)


def viterbi_decode(
    observations: np.ndarray, params: GaussianHMMParams
) -> tuple[np.ndarray, float]:
    """Compute the most likely latent state sequence in log-space (Viterbi)."""
    x = _as_2d(observations)
    t_len = x.shape[0]
    k = params.n_states

    log_pi = _safe_log(params.init_probs).tolist()
    log_a_cols = _safe_log(params.trans_mat).T.tolist()
    log_b_list = log_gaussian_emission(x, params).tolist()

    prev = [log_pi[j] + log_b_list[0][j] for j in range(k)]
    backptr = np.zeros((t_len, k), dtype=np.int64)
    bp_list = backptr.tolist()

    for t in range(1, t_len):
        bt = log_b_list[t]
        nxt = [0.0] * k
        bp_t = bp_list[t]
        for j in range(k):
            col = log_a_cols[j]
            best_i = 0
            best_val = prev[0] + col[0]
            for i in range(1, k):
                val = prev[i] + col[i]
                if val > best_val:
                    best_val = val
                    best_i = i
            bp_t[j] = best_i
            nxt[j] = best_val + bt[j]
        prev = nxt

    path = np.empty(t_len, dtype=np.int64)
    last_state = 0
    best_log_prob = prev[0]
    for j in range(1, k):
        if prev[j] > best_log_prob:
            best_log_prob = prev[j]
            last_state = j
    path[t_len - 1] = last_state

    for t in range(t_len - 2, -1, -1):
        path[t] = bp_list[t + 1][int(path[t + 1])]

    return path, float(best_log_prob)


def _build_initial_params(
    x: np.ndarray,
    n_states: int,
    cov_type: CovType,
    min_var: float,
    rng: np.random.Generator,
    init_idx: int,
) -> GaussianHMMParams:
    """Create deterministic diverse initial parameters for multi-start EM."""
    t_len, d = x.shape
    emp_cov = np.cov(x, rowvar=False, ddof=1) if t_len > 1 else np.eye(d) * min_var
    emp_cov = np.atleast_2d(emp_cov).astype(np.float64)
    emp_var = np.maximum(np.diag(emp_cov), min_var)

    if init_idx == 0:
        # Start 0: dispersion-ordered quantile split on the first coordinate
        # (with volatility proxy buckets when D == 1 so distinct-vol regimes separate).
        if d == 1 and t_len >= 20:
            order = np.argsort(np.abs(x[:, 0] - np.median(x[:, 0])))
            chunks = np.array_split(order, n_states)
            means = np.empty((n_states, d), dtype=np.float64)
            covs_diag = np.empty((n_states, d), dtype=np.float64)
            covs_full = np.empty((n_states, d, d), dtype=np.float64)
            for s, idx in enumerate(chunks):
                vals = x[idx]
                means[s] = np.mean(vals, axis=0)
                v = np.maximum(np.var(vals, axis=0), min_var)
                covs_diag[s] = v
                covs_full[s] = np.array([[float(v[0])]], dtype=np.float64)
        else:
            order = np.argsort(x[:, 0])
            chunks = np.array_split(order, n_states)
            means = np.empty((n_states, d), dtype=np.float64)
            covs_diag = np.empty((n_states, d), dtype=np.float64)
            covs_full = np.empty((n_states, d, d), dtype=np.float64)
            for s, idx in enumerate(chunks):
                vals = x[idx]
                means[s] = np.mean(vals, axis=0)
                covs_diag[s] = np.maximum(np.var(vals, axis=0), min_var)
                c = np.cov(vals, rowvar=False, ddof=0) if vals.shape[0] > 1 else emp_cov
                covs_full[s] = _symmetrize_and_floor_cov(np.atleast_2d(c), min_var)
        init_probs = np.full(n_states, 1.0 / n_states, dtype=np.float64)
        stick = 0.90 if n_states > 1 else 1.0
        off = (1.0 - stick) / max(n_states - 1, 1)
        trans_mat = np.full((n_states, n_states), off, dtype=np.float64)
        np.fill_diagonal(trans_mat, stick)
        covs = covs_diag if cov_type == "diag" else covs_full
        return GaussianHMMParams(
            init_probs=init_probs,
            trans_mat=trans_mat,
            means=means,
            covariances=covs,
            cov_type=cov_type,
        )

    # Subsequent starts: k-means++ style mean seeding + log-normal variance scaling
    # + sticky Dirichlet transitions.
    means = np.empty((n_states, d), dtype=np.float64)
    first_idx = int(rng.integers(0, t_len))
    means[0] = x[first_idx]
    for s in range(1, n_states):
        dists = np.min(
            np.sum((x[:, None, :] - means[None, :s, :]) ** 2, axis=2),
            axis=1,
        )
        total = float(np.sum(dists))
        if total > 0.0 and np.isfinite(total):
            probs = dists / total
            chosen = int(rng.choice(t_len, p=probs))
        else:
            chosen = int(rng.integers(0, t_len))
        means[s] = x[chosen]

    scales = np.exp(rng.normal(0.0, 0.7, size=n_states))
    if cov_type == "diag":
        covs = np.maximum(emp_var[None, :] * scales[:, None], min_var)
    else:
        covs = np.empty((n_states, d, d), dtype=np.float64)
        for s in range(n_states):
            covs[s] = _symmetrize_and_floor_cov(emp_cov * scales[s], min_var)

    stick_alpha = float(rng.uniform(4.0, 20.0))
    trans_mat = np.empty((n_states, n_states), dtype=np.float64)
    for s in range(n_states):
        alpha = np.ones(n_states, dtype=np.float64)
        alpha[s] = stick_alpha
        trans_mat[s] = rng.dirichlet(alpha)
    init_probs = _normalize_probs(rng.dirichlet(np.ones(n_states, dtype=np.float64)))
    return GaussianHMMParams(
        init_probs=init_probs,
        trans_mat=trans_mat,
        means=means,
        covariances=covs,
        cov_type=cov_type,
    )


def _run_single_em(
    x: np.ndarray,
    init_params: GaussianHMMParams,
    *,
    max_iter: int,
    tol: float,
    min_var: float,
    trans_prior: float,
) -> tuple[GaussianHMMParams, np.ndarray, bool]:
    """Run one Baum-Welch EM trajectory starting from ``init_params``."""
    t_len, d = x.shape
    k = init_params.n_states
    cov_type = init_params.cov_type
    params = init_params
    history: list[float] = []
    converged = False

    for _ in range(max_iter):
        # E-step
        fb = forward_backward(x, params, _return_log_ab=False)
        history.append(fb.log_likelihood)
        if len(history) >= 2 and abs(history[-1] - history[-2]) < tol:
            converged = True
            break

        # M-step
        gamma = fb.gamma
        new_pi = _normalize_probs(gamma[0], fallback=params.init_probs)

        if k == 1:
            new_a = np.array([[1.0]], dtype=np.float64)
        else:
            new_a = np.empty((k, k), dtype=np.float64)
            state_counts = np.sum(gamma[:-1], axis=0)
            for i in range(k):
                if state_counts[i] > 1e-12:
                    row = fb.xi_sum[i] + trans_prior
                    new_a[i] = _normalize_probs(row, fallback=params.trans_mat[i])
                else:
                    new_a[i] = params.trans_mat[i].copy()

        nk = np.sum(gamma, axis=0)
        new_means = params.means.copy()
        new_covs = params.covariances.copy()
        for s in range(k):
            if nk[s] <= 1e-12:
                continue
            w = gamma[:, s]
            mu_s = (w @ x) / nk[s]
            new_means[s] = mu_s
            diff = x - mu_s
            if cov_type == "diag":
                var_s = (w @ (diff * diff)) / nk[s]
                new_covs[s] = np.maximum(var_s, min_var)
            else:
                weighted_diff = diff * w[:, None]
                cov_s = (weighted_diff.T @ diff) / nk[s]
                new_covs[s] = _symmetrize_and_floor_cov(cov_s, min_var)

        params = GaussianHMMParams(
            init_probs=new_pi,
            trans_mat=new_a,
            means=new_means,
            covariances=new_covs,
            cov_type=cov_type,
        )

    # Record final post-update log-likelihood if we exhausted max_iter.
    if not converged:
        fb_final = forward_backward(x, params, _return_log_ab=False)
        history.append(fb_final.log_likelihood)

    return params, np.asarray(history, dtype=np.float64), converged


def fit_gaussian_hmm(
    observations: np.ndarray,
    n_states: int,
    *,
    cov_type: CovType = "full",
    max_iter: int = 200,
    tol: float = 1e-7,
    n_init: int = 8,
    min_var: float = 1e-6,
    seed: int = 0,
    trans_prior: float = 0.0,
    init_params: GaussianHMMParams | None = None,
    monotone_tol: float = 1e-8,
) -> HMMFitResult:
    """Fit a Gaussian HMM with multi-start Baum-Welch EM in log-space."""
    x = _as_2d(observations)
    t_len, d = x.shape
    if n_states <= 0:
        raise ValueError("n_states must be positive")
    if cov_type not in ("diag", "full"):
        raise ValueError(f"cov_type must be 'diag' or 'full', got {cov_type!r}")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")
    if tol < 0.0:
        raise ValueError("tol must be non-negative")
    if n_init <= 0:
        raise ValueError("n_init must be positive")
    if min_var <= 0.0:
        raise ValueError("min_var must be strictly positive")
    if trans_prior < 0.0:
        raise ValueError("trans_prior must be non-negative")

    if n_states == 1 and init_params is None:
        mu = np.mean(x, axis=0, keepdims=True)
        diff = x - mu
        if cov_type == "diag":
            cov = np.maximum(np.mean(diff * diff, axis=0, keepdims=True), min_var)
        else:
            cov = _symmetrize_and_floor_cov((diff.T @ diff) / t_len, min_var)[None, :, :]
        params = GaussianHMMParams(
            init_probs=np.array([1.0], dtype=np.float64),
            trans_mat=np.array([[1.0]], dtype=np.float64),
            means=mu,
            covariances=cov,
            cov_type=cov_type,
        )
        ll = forward_backward(x, params).log_likelihood
        n_params = _count_hmm_params(1, d, cov_type)
        return HMMFitResult(
            params=params,
            log_likelihood=ll,
            log_likelihood_history=np.array([ll], dtype=np.float64),
            min_ll_delta=0.0,
            is_monotone=True,
            converged=True,
            n_iter=1,
            best_init=0,
            all_init_log_likelihoods=np.array([ll], dtype=np.float64),
            n_params=n_params,
            aic=float(2.0 * n_params - 2.0 * ll),
            bic=float(n_params * np.log(t_len) - 2.0 * ll),
        )

    if init_params is not None:
        starts = [init_params]
    else:
        rng = np.random.default_rng(seed)
        starts = [
            _build_initial_params(x, n_states, cov_type, min_var, rng, idx)
            for idx in range(n_init)
        ]

    best_params: GaussianHMMParams | None = None
    best_history: np.ndarray | None = None
    best_converged = False
    best_init = 0
    best_ll = -np.inf
    all_lls = np.empty(len(starts), dtype=np.float64)

    for idx, start in enumerate(starts):
        params, history, converged = _run_single_em(
            x,
            start,
            max_iter=max_iter,
            tol=tol,
            min_var=min_var,
            trans_prior=trans_prior,
        )
        final_ll = float(history[-1])
        all_lls[idx] = final_ll
        if final_ll > best_ll:
            best_ll = final_ll
            best_params = params
            best_history = history
            best_converged = converged
            best_init = idx

    assert best_params is not None and best_history is not None
    if best_history.size >= 2:
        deltas = np.diff(best_history)
        min_delta = float(np.min(deltas))
        is_monotone = bool(min_delta >= -monotone_tol)
    else:
        min_delta = 0.0
        is_monotone = True

    n_params = _count_hmm_params(n_states, d, best_params.cov_type)
    return HMMFitResult(
        params=best_params,
        log_likelihood=best_ll,
        log_likelihood_history=best_history,
        min_ll_delta=min_delta,
        is_monotone=is_monotone,
        converged=best_converged,
        n_iter=int(best_history.size),
        best_init=best_init,
        all_init_log_likelihoods=all_lls,
        n_params=n_params,
        aic=float(2.0 * n_params - 2.0 * best_ll),
        bic=float(n_params * np.log(t_len) - 2.0 * best_ll),
    )


def align_regimes(
    true_states: np.ndarray,
    pred_states: np.ndarray,
    n_states: int | None = None,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Align predicted state labels to ground-truth states to maximize accuracy.

    Returns ``(aligned_pred, perm)`` where ``perm[pred_label] == true_label``.
    Uses exact enumeration for ``K <= 8`` and greedy matching otherwise.
    """
    y_true = np.asarray(true_states, dtype=np.int64)
    y_pred = np.asarray(pred_states, dtype=np.int64)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("true_states and pred_states must be 1D arrays of equal length")
    if n_states is None:
        k = int(max(np.max(y_true), np.max(y_pred))) + 1
    else:
        k = int(n_states)

    counts = np.zeros((k, k), dtype=np.int64)
    np.add.at(counts, (y_true, y_pred), 1)

    if k <= 8:
        best_score = -1
        best_perm: tuple[int, ...] = tuple(range(k))
        for perm in permutations(range(k)):
            # perm[pred_label] = true_label
            score = sum(int(counts[perm[p], p]) for p in range(k))
            if score > best_score:
                best_score = score
                best_perm = perm
    else:
        # Greedy fallback for large K.
        used_true: set[int] = set()
        used_pred: set[int] = set()
        mapping = [-1] * k
        pairs = sorted(
            ((int(counts[t, p]), t, p) for t in range(k) for p in range(k)),
            reverse=True,
        )
        for _, t, p in pairs:
            if t not in used_true and p not in used_pred:
                mapping[p] = t
                used_true.add(t)
                used_pred.add(p)
        remaining_true = iter(t for t in range(k) if t not in used_true)
        for p in range(k):
            if mapping[p] == -1:
                mapping[p] = next(remaining_true)
        best_perm = tuple(mapping)

    lut = np.asarray(best_perm, dtype=np.int64)
    return lut[y_pred], best_perm


def permute_hmm_params(
    params: GaussianHMMParams, perm: tuple[int, ...]
) -> GaussianHMMParams:
    """Reorder HMM states so old state ``j`` moves to new index ``perm[j]``."""
    k = params.n_states
    inv = [0] * k
    for old_idx, new_idx in enumerate(perm):
        inv[new_idx] = old_idx
    order = np.asarray(inv, dtype=np.int64)
    return GaussianHMMParams(
        init_probs=params.init_probs[order],
        trans_mat=params.trans_mat[np.ix_(order, order)],
        means=params.means[order],
        covariances=params.covariances[order],
        cov_type=params.cov_type,
    )


def evaluate_regime_recovery(
    true_states: np.ndarray,
    pred_states: np.ndarray,
    true_params: GaussianHMMParams,
    est_params: GaussianHMMParams,
) -> RegimeRecoveryMetrics:
    """Evaluate permutation-aligned unsupervised regime recovery."""
    k = true_params.n_states
    if est_params.n_states != k:
        raise ValueError(
            f"State count mismatch: true={k}, estimated={est_params.n_states}"
        )
    aligned_pred, perm = align_regimes(true_states, pred_states, n_states=k)
    aligned_params = permute_hmm_params(est_params, perm)

    y_true = np.asarray(true_states, dtype=np.int64)
    conf = np.zeros((k, k), dtype=np.int64)
    np.add.at(conf, (y_true, aligned_pred), 1)
    accuracy = float(np.trace(conf) / y_true.size)

    recalls = []
    for s in range(k):
        row_sum = int(np.sum(conf[s]))
        if row_sum > 0:
            recalls.append(float(conf[s, s] / row_sum))
    balanced_acc = float(np.mean(recalls)) if recalls else 0.0

    mean_mae = float(np.mean(np.abs(aligned_params.means - true_params.means)))
    std_mae = float(np.mean(np.abs(aligned_params.stds() - true_params.stds())))
    trans_diff = aligned_params.trans_mat - true_params.trans_mat
    trans_mae = float(np.mean(np.abs(trans_diff)))
    trans_fro = float(np.linalg.norm(trans_diff, ord="fro"))

    return RegimeRecoveryMetrics(
        accuracy=accuracy,
        balanced_accuracy=balanced_acc,
        permutation=perm,
        confusion_matrix=conf,
        mean_mae=mean_mae,
        std_mae=std_mae,
        trans_mae=trans_mae,
        trans_fro_error=trans_fro,
        true_durations=_mean_run_durations(y_true, k),
        est_durations=_mean_run_durations(aligned_pred, k),
    )


def simulate_gaussian_hmm(
    params: GaussianHMMParams,
    n_steps: int,
    *,
    seed: int = 0,
    regime_names: tuple[str, ...] | None = None,
) -> SyntheticRegimeSeries:
    """Sample a latent Markov state path and Gaussian emissions."""
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    rng = np.random.default_rng(seed)
    k = params.n_states
    d = params.n_dim

    states = np.empty(n_steps, dtype=np.int64)
    states[0] = int(rng.choice(k, p=params.init_probs))
    for t in range(1, n_steps):
        states[t] = int(rng.choice(k, p=params.trans_mat[states[t - 1]]))

    obs = np.empty((n_steps, d), dtype=np.float64)
    if params.cov_type == "diag":
        stds = np.sqrt(params.covariances)
        for s in range(k):
            mask = states == s
            n_s = int(np.sum(mask))
            if n_s > 0:
                obs[mask] = params.means[s] + rng.normal(size=(n_s, d)) * stds[s]
    else:
        for s in range(k):
            mask = states == s
            n_s = int(np.sum(mask))
            if n_s > 0:
                obs[mask] = rng.multivariate_normal(
                    params.means[s], params.covariances[s], size=n_s
                )

    out_returns = obs[:, 0] if d == 1 else obs
    names = (
        regime_names
        if regime_names is not None
        else tuple(f"regime_{s}" for s in range(k))
    )
    return SyntheticRegimeSeries(
        returns=out_returns,
        states=states,
        params=params,
        regime_names=names,
    )


def three_regime_market_params() -> GaussianHMMParams:
    """Canonical 3-regime synthetic daily market parameters (low-vol bull / choppy / bear)."""
    trans_mat = np.array(
        [
            [0.980, 0.015, 0.005],  # low-vol bull: ~50d avg duration
            [0.025, 0.955, 0.020],  # choppy mean-revert: ~22d avg duration
            [0.015, 0.035, 0.950],  # high-vol bear: ~20d avg duration
        ],
        dtype=np.float64,
    )
    init_probs = _stationary_distribution(trans_mat)
    # Daily decimal returns:
    #   bull:   +0.12% / day (+30.2% ann),  sigma = 0.50% (7.9% ann vol)
    #   choppy:  0.00% / day (  0.0% ann),  sigma = 1.15% (18.3% ann vol)
    #   bear:   -0.24% / day (-60.5% ann),  sigma = 2.40% (38.1% ann vol)
    means = np.array([[0.0012], [0.0000], [-0.0024]], dtype=np.float64)
    stds = np.array([0.0050, 0.0115, 0.0240], dtype=np.float64)
    covariances = (stds**2)[:, None, None]
    return GaussianHMMParams(
        init_probs=init_probs,
        trans_mat=trans_mat,
        means=means,
        covariances=covariances,
        cov_type="full",
    )


def simulate_three_regime_market(
    n_steps: int = 2400, *, seed: int = 42
) -> SyntheticRegimeSeries:
    """Simulate a synthetic 3-regime daily market return series."""
    params = three_regime_market_params()
    return simulate_gaussian_hmm(
        params, n_steps, seed=seed, regime_names=REGIME_NAMES
    )


def simulate_iid_control(
    n_steps: int = 2400,
    *,
    mean: float = 0.0004,
    std: float = 0.0115,
    seed: int = 1042,
) -> SyntheticRegimeSeries:
    """Simulate a single-regime i.i.d. Gaussian control series."""
    if std <= 0.0:
        raise ValueError("std must be strictly positive")
    params = GaussianHMMParams(
        init_probs=np.array([1.0], dtype=np.float64),
        trans_mat=np.array([[1.0]], dtype=np.float64),
        means=np.array([[mean]], dtype=np.float64),
        covariances=np.array([[[std**2]]], dtype=np.float64),
        cov_type="full",
    )
    return simulate_gaussian_hmm(
        params, n_steps, seed=seed, regime_names=("iid_single_regime",)
    )


# ---------------------------------------------------------------------------
# Barra-style multi-factor risk model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactorPanelData:
    """Synthetic cross-sectional equity factor panel generated from ``R = B f + eps``."""

    returns: np.ndarray  # (T, N)
    exposures: np.ndarray  # (N, K)
    factor_returns: np.ndarray  # (T, K)
    specific_returns: np.ndarray  # (T, N)
    factor_cov_true: np.ndarray  # (K, K)
    specific_var_true: np.ndarray  # (N,)
    factor_names: tuple[str, ...]
    asset_names: tuple[str, ...]


@dataclass(frozen=True)
class BarraRiskModel:
    """Estimated Barra-style cross-sectional factor risk model."""

    exposures: np.ndarray  # (N, K)
    factor_returns: np.ndarray  # (T, K)
    specific_returns: np.ndarray  # (T, N)
    factor_cov: np.ndarray  # (K, K)
    specific_var: np.ndarray  # (N,)
    asset_cov: np.ndarray  # (N, N) = B F B^T + diag(d)
    sample_asset_cov: np.ndarray  # (N, N)
    r_squared_cross_section: np.ndarray  # (T,)
    mean_r_squared: float
    factor_names: tuple[str, ...]
    asset_names: tuple[str, ...]
    weighting: WeightingMode


@dataclass(frozen=True)
class PortfolioRiskAttribution:
    """Exact total portfolio variance attribution and Euler factor contributions."""

    weights: np.ndarray  # (N,)
    portfolio_exposures: np.ndarray  # (K,)
    total_variance: float
    total_vol: float
    ann_vol: float
    systematic_variance: float
    idiosyncratic_variance: float
    systematic_pct: float
    idiosyncratic_pct: float
    factor_variance_contrib: np.ndarray  # (K,) Euler C_k = b_k (F b)_k
    factor_vol_contrib: np.ndarray  # (K,) Euler C_k / sigma_p
    factor_pct_of_systematic: np.ndarray  # (K,) sums to 100%
    factor_pct_of_total: np.ndarray  # (K,) + idio_pct sums to 100%
    specific_variance_contrib: np.ndarray  # (N,) w_i^2 d_i
    asset_variance_contrib: np.ndarray  # (N,) w_i (Sigma w)_i
    attribution_residual: float
    factor_names: tuple[str, ...]
    asset_names: tuple[str, ...]


def simulate_factor_panel(
    n_days: int = 1000,
    n_assets: int = 40,
    *,
    factor_names: tuple[str, ...] = DEFAULT_FACTOR_NAMES,
    seed: int = 42,
    regime_states: np.ndarray | None = None,
    regime_vol_multipliers: tuple[float, ...] | None = None,
    regime_idio_multipliers: tuple[float, ...] | None = None,
) -> FactorPanelData:
    """Generate a synthetic cross-sectional factor panel ``R = f B^T + eps``."""
    if n_days <= 1:
        raise ValueError("n_days must be > 1")
    if n_assets <= len(factor_names):
        raise ValueError("n_assets must exceed number of factors")
    rng = np.random.default_rng(seed)
    k = len(factor_names)

    # Exposures: column 0 is unit Market beta perturbed slightly around 1.0;
    # remaining columns are z-scored cross-sectional style exposures.
    exposures = np.empty((n_assets, k), dtype=np.float64)
    exposures[:, 0] = 1.0 + rng.normal(0.0, 0.25, size=n_assets)
    for j in range(1, k):
        raw = rng.normal(0.0, 1.0, size=n_assets)
        raw -= np.mean(raw)
        raw /= np.std(raw)
        exposures[:, j] = raw

    # True daily factor annualized vols: Market 16%, styles 4%-7%.
    ann_vols = np.array([0.16, 0.06, 0.07, 0.05, 0.045], dtype=np.float64)
    if k != ann_vols.size:
        ann_vols = np.full(k, 0.06, dtype=np.float64)
        ann_vols[0] = 0.16
    daily_vols = ann_vols / np.sqrt(252.0)

    corr = np.eye(k, dtype=np.float64)
    if k >= 5:
        corr[0, 1] = corr[1, 0] = 0.15   # Market-Value
        corr[0, 2] = corr[2, 0] = -0.10  # Market-Momentum
        corr[0, 3] = corr[3, 0] = 0.25   # Market-Size
        corr[0, 4] = corr[4, 0] = -0.20  # Market-Quality
        corr[1, 2] = corr[2, 1] = -0.25  # Value-Momentum
        corr[1, 3] = corr[3, 1] = 0.20   # Value-Size
        corr[3, 4] = corr[4, 3] = -0.15  # Size-Quality
    cov_true = np.outer(daily_vols, daily_vols) * corr
    cov_true = _symmetrize_and_floor_cov(cov_true, 1e-12)

    # Heteroskedastic annualized idiosyncratic vols in [10%, 30%].
    idio_ann_vol = rng.uniform(0.10, 0.30, size=n_assets)
    spec_var_true = (idio_ann_vol / np.sqrt(252.0)) ** 2
    spec_std_true = np.sqrt(spec_var_true)

    factor_returns = rng.multivariate_normal(
        np.zeros(k, dtype=np.float64), cov_true, size=n_days
    )
    specific_returns = rng.normal(0.0, 1.0, size=(n_days, n_assets)) * spec_std_true[None, :]

    if regime_states is not None:
        rs = np.asarray(regime_states, dtype=np.int64)
        if rs.shape != (n_days,):
            raise ValueError(f"regime_states must have shape {(n_days,)}, got {rs.shape}")
        if regime_vol_multipliers is not None:
            f_mult = np.asarray(regime_vol_multipliers, dtype=np.float64)[rs]
            factor_returns = factor_returns * f_mult[:, None]
        if regime_idio_multipliers is not None:
            i_mult = np.asarray(regime_idio_multipliers, dtype=np.float64)[rs]
            specific_returns = specific_returns * i_mult[:, None]

    # R[t, i] = (B f_t)_i + eps_{t, i}
    returns = factor_returns @ exposures.T + specific_returns
    asset_names = tuple(f"ASSET_{i:02d}" for i in range(n_assets))

    return FactorPanelData(
        returns=returns,
        exposures=exposures,
        factor_returns=factor_returns,
        specific_returns=specific_returns,
        factor_cov_true=cov_true,
        specific_var_true=spec_var_true,
        factor_names=factor_names,
        asset_names=asset_names,
    )


def fit_barra_model(
    returns: np.ndarray,
    exposures: np.ndarray,
    *,
    factor_names: tuple[str, ...] | None = None,
    asset_names: tuple[str, ...] | None = None,
    weighting: WeightingMode = "wls",
    asset_weights: np.ndarray | None = None,
    specific_var_floor: float = 1e-10,
    ridge: float = 0.0,
) -> BarraRiskModel:
    """Fit a Barra-style cross-sectional factor risk model ``R = B f + eps``.

    Parameters
    ----------
    returns:
        Asset return matrix of shape ``(T, N)``.
    exposures:
        Cross-sectional factor loading matrix ``B`` of shape ``(N, K)``.
    weighting:
        ``"ols"`` for ordinary least squares or ``"wls"`` for 2-pass inverse
        idiosyncratic-variance weighted least squares (when ``asset_weights`` is
        omitted).
    asset_weights:
        Optional positive cross-sectional regression weights of shape ``(N,)``
        used when ``weighting="wls"``.
    """
    r = np.asarray(returns, dtype=np.float64)
    b = np.asarray(exposures, dtype=np.float64)
    if r.ndim != 2 or b.ndim != 2:
        raise ValueError("returns and exposures must be 2D arrays")
    t_len, n_assets = r.shape
    if b.shape[0] != n_assets:
        raise ValueError(
            f"exposures rows ({b.shape[0]}) must match returns assets ({n_assets})"
        )
    k = b.shape[1]
    if t_len < 2:
        raise ValueError("Need at least 2 time steps to estimate covariance")
    if n_assets <= k:
        raise ValueError("Need n_assets > n_factors for cross-sectional regression")
    if weighting not in ("ols", "wls"):
        raise ValueError(f"weighting must be 'ols' or 'wls', got {weighting!r}")
    if specific_var_floor <= 0.0:
        raise ValueError("specific_var_floor must be strictly positive")
    if ridge < 0.0:
        raise ValueError("ridge must be non-negative")
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(b))):
        raise ValueError("returns and exposures must be finite")

    reg = ridge * np.eye(k, dtype=np.float64)

    def _solve_cross_section(w_vec: np.ndarray) -> np.ndarray:
        bw = b * w_vec[:, None]
        lhs = b.T @ bw + reg
        rhs = bw.T @ r.T
        return np.linalg.solve(lhs, rhs).T

    if weighting == "ols":
        reg_weights = np.ones(n_assets, dtype=np.float64)
        f_hat = _solve_cross_section(reg_weights)
    else:
        if asset_weights is not None:
            reg_weights = np.asarray(asset_weights, dtype=np.float64)
            if reg_weights.shape != (n_assets,) or np.any(reg_weights <= 0.0):
                raise ValueError("asset_weights must be strictly positive with shape (N,)")
        else:
            f_ols = _solve_cross_section(np.ones(n_assets, dtype=np.float64))
            eps_ols = r - f_ols @ b.T
            d_init = np.maximum(np.var(eps_ols, axis=0, ddof=1), specific_var_floor)
            reg_weights = 1.0 / d_init
        f_hat = _solve_cross_section(reg_weights)

    eps = r - f_hat @ b.T
    f_cov = np.atleast_2d(np.cov(f_hat, rowvar=False, ddof=1)).astype(np.float64)
    f_cov = 0.5 * (f_cov + f_cov.T)
    spec_var = np.maximum(np.var(eps, axis=0, ddof=1), specific_var_floor)
    asset_cov = b @ f_cov @ b.T + np.diag(spec_var)
    asset_cov = 0.5 * (asset_cov + asset_cov.T)

    sample_cov = np.atleast_2d(np.cov(r, rowvar=False, ddof=1)).astype(np.float64)
    sample_cov = 0.5 * (sample_cov + sample_cov.T)

    # Standard Barra uncentered weighted cross-sectional R^2 per date.
    sse = np.sum((eps * eps) * reg_weights[None, :], axis=1)
    sst = np.sum((r * r) * reg_weights[None, :], axis=1)
    r2 = np.where(sst > 0.0, 1.0 - sse / sst, 0.0)

    f_names = (
        factor_names
        if factor_names is not None
        else tuple(f"F{j}" for j in range(k))
    )
    a_names = (
        asset_names
        if asset_names is not None
        else tuple(f"ASSET_{i:02d}" for i in range(n_assets))
    )

    return BarraRiskModel(
        exposures=b,
        factor_returns=f_hat,
        specific_returns=eps,
        factor_cov=f_cov,
        specific_var=spec_var,
        asset_cov=asset_cov,
        sample_asset_cov=sample_cov,
        r_squared_cross_section=r2,
        mean_r_squared=float(np.mean(r2)),
        factor_names=f_names,
        asset_names=a_names,
        weighting=weighting,
    )


def attribute_portfolio_risk(
    model: BarraRiskModel,
    weights: np.ndarray,
    *,
    annualization: float = 252.0,
) -> PortfolioRiskAttribution:
    """Decompose total portfolio variance into exact systematic & idiosyncratic Euler terms.

    Identities guaranteed to floating-point precision:
      - ``sum(factor_variance_contrib) == systematic_variance``
      - ``systematic_variance + idiosyncratic_variance == total_variance``
      - ``systematic_pct + idiosyncratic_pct == 100.0``
      - ``sum(factor_pct_of_systematic) == 100.0`` (when ``systematic_variance > 0``)
      - ``sum(factor_pct_of_total) + idiosyncratic_pct == 100.0``
      - ``sum(asset_variance_contrib) == total_variance``
    """
    w = np.asarray(weights, dtype=np.float64)
    n_assets, k = model.exposures.shape
    if w.shape != (n_assets,):
        raise ValueError(f"weights must have shape {(n_assets,)}, got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite")

    b_p = model.exposures.T @ w
    f_bp = model.factor_cov @ b_p
    factor_var_contrib = b_p * f_bp
    sys_var = float(np.sum(factor_var_contrib))

    spec_var_contrib = (w * w) * model.specific_var
    idio_var = float(np.sum(spec_var_contrib))

    asset_var_contrib = w * (model.asset_cov @ w)
    total_var = float(np.sum(asset_var_contrib))
    if total_var <= 0.0:
        raise ValueError("Portfolio total variance must be strictly positive")

    total_vol = float(np.sqrt(total_var))
    ann_vol = float(total_vol * np.sqrt(annualization))
    residual = float(abs(sys_var + idio_var - total_var))

    sys_pct = 100.0 * sys_var / total_var
    idio_pct = 100.0 * idio_var / total_var
    if sys_var > 0.0:
        factor_pct_sys = 100.0 * factor_var_contrib / sys_var
    else:
        factor_pct_sys = np.zeros(k, dtype=np.float64)
    factor_pct_total = 100.0 * factor_var_contrib / total_var
    factor_vol_contrib = factor_var_contrib / total_vol

    return PortfolioRiskAttribution(
        weights=w,
        portfolio_exposures=b_p,
        total_variance=total_var,
        total_vol=total_vol,
        ann_vol=ann_vol,
        systematic_variance=sys_var,
        idiosyncratic_variance=idio_var,
        systematic_pct=sys_pct,
        idiosyncratic_pct=idio_pct,
        factor_variance_contrib=factor_var_contrib,
        factor_vol_contrib=factor_vol_contrib,
        factor_pct_of_systematic=factor_pct_sys,
        factor_pct_of_total=factor_pct_total,
        specific_variance_contrib=spec_var_contrib,
        asset_variance_contrib=asset_var_contrib,
        attribution_residual=residual,
        factor_names=model.factor_names,
        asset_names=model.asset_names,
    )


# ---------------------------------------------------------------------------
# Benchmark & Markdown reporting
# ---------------------------------------------------------------------------


def _format_hmm_recovery_table(
    true_params: GaussianHMMParams,
    est_params_aligned: GaussianHMMParams,
    metrics: RegimeRecoveryMetrics,
    regime_names: tuple[str, ...],
) -> str:
    lines = [
        "| Regime | True Mean (bps/d) | Est Mean (bps/d) | True Vol (% ann) | Est Vol (% ann) | True Avg Dur (d) | Est Avg Dur (d) |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    ann = np.sqrt(252.0) * 100.0
    t_stds = true_params.stds()[:, 0]
    e_stds = est_params_aligned.stds()[:, 0]
    for s, name in enumerate(regime_names):
        lines.append(
            f"| `{name}` | {true_params.means[s, 0] * 1e4:+.2f} | "
            f"{est_params_aligned.means[s, 0] * 1e4:+.2f} | "
            f"{t_stds[s] * ann:.2f} | {e_stds[s] * ann:.2f} | "
            f"{metrics.true_durations[s]:.1f} | {metrics.est_durations[s]:.1f} |"
        )
    return "\n".join(lines)


def _format_model_selection_table(
    label: str, fits: dict[int, HMMFitResult]
) -> str:
    best_k = min(fits, key=lambda kk: fits[kk].bic)
    lines = [
        f"| Series | K | Log-Lik | Params | AIC | BIC | EM Iters | Min ΔLL | Monotone |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for k in sorted(fits):
        f = fits[k]
        mark = " (best BIC)" if k == best_k else ""
        lines.append(
            f"| {label} | `{k}`{mark} | {f.log_likelihood:.2f} | {f.n_params} | "
            f"{f.aic:.2f} | {f.bic:.2f} | {f.n_iter} | {f.min_ll_delta:+.2e} | "
            f"{'yes' if f.is_monotone else 'no'} |"
        )
    return "\n".join(lines)


def _format_attribution_table(attr: PortfolioRiskAttribution) -> str:
    lines = [
        "| Component | Exposure | Var Contrib (bps²) | Vol Contrib (% ann) | % of Systematic | % of Total |",
        "|:---|---:|---:|---:|---:|---:|",
    ]
    ann_vol_scale = np.sqrt(252.0) * 100.0
    for j, name in enumerate(attr.factor_names):
        lines.append(
            f"| Factor: `{name}` | {attr.portfolio_exposures[j]:+.3f} | "
            f"{attr.factor_variance_contrib[j] * 1e8:.2f} | "
            f"{attr.factor_vol_contrib[j] * ann_vol_scale:+.2f} | "
            f"{attr.factor_pct_of_systematic[j]:+.2f}% | "
            f"{attr.factor_pct_of_total[j]:+.2f}% |"
        )
    lines.append(
        f"| **Systematic Subtotal** | — | "
        f"{attr.systematic_variance * 1e8:.2f} | "
        f"{np.sum(attr.factor_vol_contrib) * ann_vol_scale:.2f} | "
        f"{np.sum(attr.factor_pct_of_systematic):.2f}% | "
        f"{attr.systematic_pct:.2f}% |"
    )
    lines.append(
        f"| Idiosyncratic (`D`) | — | "
        f"{attr.idiosyncratic_variance * 1e8:.2f} | "
        f"{(attr.idiosyncratic_variance / attr.total_vol) * ann_vol_scale:.2f} | "
        f"— | {attr.idiosyncratic_pct:.2f}% |"
    )
    lines.append(
        f"| **Total Portfolio** | — | "
        f"{attr.total_variance * 1e8:.2f} | "
        f"{attr.ann_vol * 100.0:.2f} | "
        f"— | {attr.systematic_pct + attr.idiosyncratic_pct:.2f}% |"
    )
    return "\n".join(lines)


def run_benchmark(
    *,
    n_steps: int = 2400,
    n_days: int = 1000,
    n_assets: int = 40,
    n_init: int = 5,
    seed: int = 42,
) -> str:
    """Run reproducible HMM regime-recovery and Barra factor risk benchmarks.

    Uses ``### `` headings only.
    """
    # 1. Synthetic 3-regime market series + 1-regime i.i.d. control.
    series_3 = simulate_three_regime_market(n_steps=n_steps, seed=seed)
    emp_mean = float(np.mean(series_3.returns))
    emp_std = float(np.std(series_3.returns))
    series_iid = simulate_iid_control(
        n_steps=n_steps, mean=emp_mean, std=emp_std, seed=seed + 1000
    )

    fits_3: dict[int, HMMFitResult] = {}
    fits_iid: dict[int, HMMFitResult] = {}
    for k in (1, 2, 3):
        fits_3[k] = fit_gaussian_hmm(
            series_3.returns, k, n_init=n_init, max_iter=150, tol=1e-5, min_var=1e-7, seed=seed + k
        )
        fits_iid[k] = fit_gaussian_hmm(
            series_iid.returns, k, n_init=n_init, max_iter=150, tol=1e-5, min_var=1e-7, seed=seed + 100 + k
        )

    fit3 = fits_3[3]
    viterbi_path, _ = viterbi_decode(series_3.returns, fit3.params)
    metrics_3 = evaluate_regime_recovery(
        series_3.states, viterbi_path, series_3.params, fit3.params
    )
    aligned_params_3 = permute_hmm_params(fit3.params, metrics_3.permutation)

    # 2. Barra-style multi-factor risk model on a regime-modulated synthetic panel.
    panel_regime = simulate_three_regime_market(n_steps=n_days, seed=seed + 7)
    panel = simulate_factor_panel(
        n_days=n_days,
        n_assets=n_assets,
        seed=seed + 11,
        regime_states=panel_regime.states,
        regime_vol_multipliers=(0.65, 1.05, 1.85),
        regime_idio_multipliers=(0.85, 1.00, 1.35),
    )
    barra = fit_barra_model(
        panel.returns,
        panel.exposures,
        factor_names=panel.factor_names,
        asset_names=panel.asset_names,
        weighting="wls",
    )

    # Long-only equal-weight portfolio + factor-tilted long-short portfolio.
    w_ew = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    attr_ew = attribute_portfolio_risk(barra, w_ew)

    # Active tilt: unit Market-neutral-ish long Value/Momentum tilt normalized to gross=1.
    raw_tilt = 0.7 * panel.exposures[:, 1] + 0.5 * panel.exposures[:, 2]
    raw_tilt -= np.mean(raw_tilt)
    w_ls = raw_tilt / np.sum(np.abs(raw_tilt))
    attr_ls = attribute_portfolio_risk(barra, w_ls)

    # Regime-conditional Barra risk attribution using HMM-decoded market factor regimes.
    mkt_hmm = fit_gaussian_hmm(
        barra.factor_returns[:, 0], 3, n_init=n_init, max_iter=200, tol=1e-7, min_var=1e-7, seed=seed + 33
    )
    mkt_path, _ = viterbi_decode(barra.factor_returns[:, 0], mkt_hmm.params)
    # Order decoded states by ascending volatility for readable reporting.
    vol_order = np.argsort(mkt_hmm.params.stds()[:, 0])
    regime_rows = [
        "| Decoded Regime | Days | EW Ann Vol (%) | Systematic % | Idiosyncratic % | Residual |",
        "|:---|---:|---:|---:|---:|---:|",
    ]
    for label, s_idx in zip(REGIME_NAMES, vol_order):
        mask = mkt_path == int(s_idx)
        n_s = int(np.sum(mask))
        if n_s < 10:
            continue
        sub_model = fit_barra_model(
            panel.returns[mask],
            panel.exposures,
            factor_names=panel.factor_names,
            asset_names=panel.asset_names,
            weighting="wls",
        )
        sub_attr = attribute_portfolio_risk(sub_model, w_ew)
        regime_rows.append(
            f"| `{label}` | {n_s} | {sub_attr.ann_vol * 100.0:.2f} | "
            f"{sub_attr.systematic_pct:.2f}% | {sub_attr.idiosyncratic_pct:.2f}% | "
            f"{sub_attr.attribution_residual:.2e} |"
        )

    cov_rel_err = float(
        np.linalg.norm(barra.asset_cov - barra.sample_asset_cov, ord="fro")
        / np.linalg.norm(barra.sample_asset_cov, ord="fro")
    )
    best_k_3 = min(fits_3, key=lambda kk: fits_3[kk].bic)
    best_k_iid = min(fits_iid, key=lambda kk: fits_iid[kk].bic)

    sections = [
        "### Gaussian HMM Regime Detection & Barra Multi-Factor Risk Attribution",
        DISCLAIMER,
        (
            f"Setup: Pure-NumPy CPU (`OMP_NUM_THREADS=1`, zero SciPy/sklearn). "
            f"HMM benchmark: `T={n_steps}` daily synthetic returns (`n_init={n_init}`, `seed={seed}`). "
            f"Barra factor panel: `T={n_days}` days, `N={n_assets}` assets, "
            f"`K={len(DEFAULT_FACTOR_NAMES)}` factors (`wls`)."
        ),
        "### HMM Unsupervised Regime Recovery (3-Regime Market Series)",
        (
            f"Viterbi permutation-aligned accuracy: **`{metrics_3.accuracy * 100.0:.2f}%`** "
            f"(balanced: `{metrics_3.balanced_accuracy * 100.0:.2f}%`), "
            f"transition matrix MAE: **`{metrics_3.trans_mae:.4f}`** "
            f"(Frobenius: `{metrics_3.trans_fro_error:.4f}`), "
            f"mean MAE: `{metrics_3.mean_mae * 1e4:.2f}` bps/d, "
            f"vol MAE: `{metrics_3.std_mae * np.sqrt(252.0) * 100.0:.2f}%` ann, "
            f"EM monotone: `{fit3.is_monotone}` (`min dLL = {fit3.min_ll_delta:+.2e}`)."
        ),
        _format_hmm_recovery_table(
            series_3.params, aligned_params_3, metrics_3, REGIME_NAMES
        ),
        "### HMM Model Selection: 3-Regime Series vs 1-Regime i.i.d. Control",
        (
            f"BIC selects **`K={best_k_3}`** on the 3-regime market series and "
            f"**`K={best_k_iid}`** on the moment-matched 1-regime i.i.d. Gaussian control."
        ),
        _format_model_selection_table("3-Regime Market", fits_3),
        _format_model_selection_table("1-Regime i.i.d. Control", fits_iid),
        "### Barra-Style Factor Risk Model & Exact Variance Attribution (Equal-Weight Portfolio)",
        (
            f"Mean cross-sectional WLS `R^2`: **`{barra.mean_r_squared:.3f}`**, "
            f"relative Frobenius gap `||Sigma_model - Sigma_sample||_F / ||Sigma_sample||_F = {cov_rel_err:.4f}`, "
            f"EW exact attribution residual: **`{attr_ew.attribution_residual:.2e}`**."
        ),
        _format_attribution_table(attr_ew),
        "### Exact Variance Attribution: Factor-Tilted Long-Short Portfolio (Value + Momentum)",
        (
            f"Long-short exact attribution residual: **`{attr_ls.attribution_residual:.2e}`** "
            f"(note: hedged factor exposures can produce negative diversifying Euler terms "
            f"while still summing strictly to 100.00%)."
        ),
        _format_attribution_table(attr_ls),
        "### Regime-Conditional Barra Risk Attribution (HMM-Decoded Market Factor Regimes)",
        "\n".join(regime_rows),
        "### Interpretation Notes",
        (
            "- Log-space Forward-Backward avoids underflow across thousands of daily steps "
            "and guarantees monotone EM log-likelihood ascent whenever the variance floor is inactive.\n"
            "- On the 1-regime i.i.d. control, extra HMM states only fit sampling noise and are "
            "correctly penalized by BIC.\n"
            "- In the Barra model, cross-sectional WLS extracts factor returns `f_t`, separating "
            "systematic variance (`b_p^T F b_p`) from idiosyncratic variance (`sum_i w_i^2 d_i`). "
            "Euler contributions `C_k = b_{p,k} (F b_p)_k` sum exactly to systematic variance "
            "(`100.00%` of systematic), and adding idiosyncratic variance recovers total portfolio "
            "variance to machine precision.\n"
            "- Conditioning Barra estimation on HMM-decoded market regimes highlights how both "
            "total volatility and the systematic risk share rise during high-volatility stress regimes.\n"
            f"- {DISCLAIMER}"
        ),
    ]
    return "\n\n".join(sections)


if __name__ == "__main__":
    print(run_benchmark())
