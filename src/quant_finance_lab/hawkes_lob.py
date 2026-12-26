"""Univariate and bivariate exponential Hawkes processes and synthetic LOB microstructure.

Implements:
- Ogata's thinning simulator for univariate and bivariate (general M-variate)
  exponential Hawkes self-/mutually-exciting point processes.
- Exact recursive O(N) log-likelihood evaluation and exact O(N) analytical
  gradients (plus optional PyTorch autograd O(N) log-likelihood on CPU).
- Branching matrix and spectral radius stability checks (rho(A / beta) < 1).
- Pure-NumPy L-BFGS maximum likelihood estimation (MLE) with parameter recovery
  benchmarking against known ground-truth (mu, alpha, beta).
- Synthetic multi-level Limit Order Book (LOB) generator driven by Hawkes
  order-flow events, computing Order Book Imbalance (OBI), weighted microprice,
  and Cont-Kukanov-Stoikov Order Flow Imbalance (OFI).
- Strictly out-of-sample (chronological, purged split) short-horizon midprice
  direction prediction using pure-NumPy L2 logistic and ridge regression vs
  majority/zero baselines, reporting AUC, Brier score, and R^2 honestly.

DISCLAIMER: Synthetic simulation for research only, not financial or trading advice.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

DISCLAIMER = (
    "DISCLAIMER: Synthetic simulation for research only, "
    "not financial or trading advice."
)


@dataclass(frozen=True)
class UnivariateHawkesParams:
    """Parameters for a univariate exponential Hawkes process."""

    mu: float
    alpha: float
    beta: float

    def validate(self) -> None:
        if not np.isfinite(self.mu) or self.mu <= 0.0:
            raise ValueError(f"mu must be positive and finite, got {self.mu}")
        if not np.isfinite(self.alpha) or self.alpha < 0.0:
            raise ValueError(f"alpha must be non-negative and finite, got {self.alpha}")
        if not np.isfinite(self.beta) or self.beta <= 0.0:
            raise ValueError(f"beta must be positive and finite, got {self.beta}")

    @property
    def branching_ratio(self) -> float:
        self.validate()
        return float(self.alpha / self.beta)

    @property
    def is_stable(self) -> bool:
        return self.branching_ratio < 1.0

    @property
    def stationary_intensity(self) -> float:
        if not self.is_stable:
            return float("inf")
        return float(self.mu / (1.0 - self.branching_ratio))


@dataclass(frozen=True)
class MultivariateHawkesParams:
    """Parameters for an M-variate exponential Hawkes process (M=2 for bivariate).

    Conditional intensity:
        lambda_m(t) = mu_m + sum_{t_j < t} alpha[m, c_j] * exp(-beta[m, c_j] * (t - t_j))
    """

    mu: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray

    def __post_init__(self) -> None:
        mu = np.asarray(self.mu, dtype=np.float64)
        if mu.ndim != 1 or mu.size == 0:
            raise ValueError(f"mu must be a non-empty 1D array, got shape {mu.shape}")
        dim = mu.size

        alpha = np.asarray(self.alpha, dtype=np.float64)
        if alpha.shape != (dim, dim):
            raise ValueError(f"alpha must have shape {(dim, dim)}, got {alpha.shape}")

        beta_raw = np.asarray(self.beta, dtype=np.float64)
        if beta_raw.ndim == 0:
            beta = np.full((dim, dim), float(beta_raw), dtype=np.float64)
        elif beta_raw.shape == (dim,):
            beta = np.repeat(beta_raw[:, None], dim, axis=1)
        elif beta_raw.shape == (dim, dim):
            beta = beta_raw.copy()
        else:
            raise ValueError(
                f"beta must be scalar, shape {(dim,)}, or {(dim, dim)}, "
                f"got {beta_raw.shape}"
            )

        object.__setattr__(self, "mu", mu.copy())
        object.__setattr__(self, "alpha", alpha.copy())
        object.__setattr__(self, "beta", beta)

    @property
    def dim(self) -> int:
        return int(self.mu.size)

    def validate(self) -> None:
        if not np.all(np.isfinite(self.mu)) or np.any(self.mu <= 0.0):
            raise ValueError(f"mu entries must be positive and finite, got {self.mu}")
        if not np.all(np.isfinite(self.alpha)) or np.any(self.alpha < 0.0):
            raise ValueError(
                f"alpha entries must be non-negative and finite, got {self.alpha}"
            )
        if not np.all(np.isfinite(self.beta)) or np.any(self.beta <= 0.0):
            raise ValueError(
                f"beta entries must be positive and finite, got {self.beta}"
            )

    @property
    def branching_matrix(self) -> np.ndarray:
        return branching_matrix(self.alpha, self.beta)

    @property
    def spectral_radius(self) -> float:
        return spectral_radius(self.alpha, self.beta)

    @property
    def is_stable(self) -> bool:
        return is_stable(self.alpha, self.beta)

    @property
    def stationary_intensity(self) -> np.ndarray:
        self.validate()
        k = self.branching_matrix
        if spectral_radius(self.alpha, self.beta) >= 1.0:
            return np.full(self.dim, np.inf, dtype=np.float64)
        return np.linalg.solve(np.eye(self.dim) - k, self.mu)


def branching_matrix(alpha: np.ndarray | float, beta: np.ndarray | float) -> np.ndarray:
    """Compute the branching ratio matrix K = alpha / beta."""
    a = np.asarray(alpha, dtype=np.float64)
    b = np.asarray(beta, dtype=np.float64)
    if np.any(b <= 0.0) or not np.all(np.isfinite(b)):
        raise ValueError("beta must be strictly positive and finite")
    if np.any(a < 0.0) or not np.all(np.isfinite(a)):
        raise ValueError("alpha must be non-negative and finite")
    k = a / b
    return np.atleast_2d(k) if k.ndim == 0 else k


def spectral_radius(alpha: np.ndarray | float, beta: np.ndarray | float) -> float:
    """Compute spectral radius rho(A / beta) of the Hawkes branching matrix."""
    k = branching_matrix(alpha, beta)
    if k.ndim == 1:
        if k.size == 1:
            return float(abs(k[0]))
        raise ValueError(f"Expected scalar or square matrix, got shape {k.shape}")
    if k.shape[0] != k.shape[1]:
        raise ValueError(f"Branching matrix must be square, got shape {k.shape}")
    eigvals = np.linalg.eigvals(k)
    return float(np.max(np.abs(eigvals)))


def is_stable(alpha: np.ndarray | float, beta: np.ndarray | float) -> bool:
    """Return True iff the Hawkes branching matrix satisfies rho(A / beta) < 1."""
    return spectral_radius(alpha, beta) < 1.0


def simulate_univariate_hawkes(
    mu: float,
    alpha: float,
    beta: float,
    horizon: float,
    rng: np.random.Generator | int | None = None,
    max_events: int = 200_000,
) -> np.ndarray:
    """Simulate a univariate exponential Hawkes process on [0, horizon] via Ogata thinning."""
    params = UnivariateHawkesParams(mu=mu, alpha=alpha, beta=beta)
    params.validate()
    if horizon <= 0.0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if not params.is_stable:
        raise ValueError(
            f"Unstable Hawkes process: branching ratio alpha/beta="
            f"{params.branching_ratio:.4f} >= 1.0"
        )

    gen = np.random.default_rng(rng)
    events: list[float] = []
    t = 0.0
    r = 0.0

    while True:
        lam_bar = params.mu + params.alpha * r
        dt = float(gen.exponential(1.0 / lam_bar))
        t_next = t + dt
        if t_next > horizon:
            break
        r_decayed = r * float(np.exp(-params.beta * dt))
        lam_cand = params.mu + params.alpha * r_decayed
        if gen.random() * lam_bar <= lam_cand:
            events.append(t_next)
            if len(events) >= max_events:
                raise RuntimeError(f"Exceeded max_events={max_events}")
            r = r_decayed + 1.0
        else:
            # Tightening the upper bound at a rejected point preserves exactness.
            r = r_decayed
        t = t_next

    return np.asarray(events, dtype=np.float64)


def simulate_bivariate_hawkes(
    mu: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray | float,
    horizon: float,
    rng: np.random.Generator | int | None = None,
    max_events: int = 200_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a bivariate (or M-variate) exponential Hawkes process via Ogata thinning.

    Returns:
        (events, event_types): sorted event timestamps in [0, horizon] and
        integer marks in {0, ..., M-1}.
    """
    params = MultivariateHawkesParams(mu=mu, alpha=alpha, beta=beta)
    params.validate()
    if horizon <= 0.0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    rho = params.spectral_radius
    if rho >= 1.0:
        raise ValueError(
            f"Unstable Hawkes process: spectral radius rho(A/beta)={rho:.4f} >= 1.0"
        )

    dim = params.dim
    gen = np.random.default_rng(rng)
    events: list[float] = []
    types: list[int] = []

    t = 0.0
    r = np.zeros((dim, dim), dtype=np.float64)
    mu_vec = params.mu
    alpha_mat = params.alpha
    beta_mat = params.beta

    while True:
        lam_bar_vec = mu_vec + np.sum(alpha_mat * r, axis=1)
        lam_bar = float(np.sum(lam_bar_vec))
        dt = float(gen.exponential(1.0 / lam_bar))
        t_next = t + dt
        if t_next > horizon:
            break

        r_decayed = r * np.exp(-beta_mat * dt)
        lam_vec = mu_vec + np.sum(alpha_mat * r_decayed, axis=1)
        lam_total = float(np.sum(lam_vec))
        u = float(gen.random() * lam_bar)

        if u <= lam_total:
            cum = np.cumsum(lam_vec)
            mark = int(np.searchsorted(cum, u, side="right"))
            if mark >= dim:
                mark = dim - 1
            events.append(t_next)
            types.append(mark)
            if len(events) >= max_events:
                raise RuntimeError(f"Exceeded max_events={max_events}")
            r = r_decayed
            r[:, mark] += 1.0
        else:
            r = r_decayed
        t = t_next

    return np.asarray(events, dtype=np.float64), np.asarray(types, dtype=np.int64)


def univariate_hawkes_loglik(
    events: np.ndarray,
    horizon: float,
    mu: float,
    alpha: float,
    beta: float,
    return_grad: bool = False,
) -> float | tuple[float, np.ndarray]:
    """Exact recursive O(N) log-likelihood (and optional gradient) for univariate Hawkes."""
    ts = np.asarray(events, dtype=np.float64)
    if ts.ndim != 1:
        raise ValueError("events must be 1D")
    if horizon <= 0.0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if mu <= 0.0 or alpha < 0.0 or beta <= 0.0:
        raise ValueError("Require mu > 0, alpha >= 0, beta > 0")
    if ts.size > 0 and (ts[0] < 0.0 or ts[-1] > horizon or np.any(np.diff(ts) < 0.0)):
        raise ValueError("events must be sorted and within [0, horizon]")

    n = ts.size
    if n == 0:
        ll = float(-mu * horizon)
        if not return_grad:
            return ll
        return ll, np.array([-horizon, 0.0, 0.0], dtype=np.float64)

    r = 0.0
    d_beta = 0.0
    log_sum = 0.0
    g_mu = 0.0
    g_alpha = 0.0
    g_beta = 0.0

    _exp = math.exp
    _log = math.log
    t_list = ts.tolist()
    prev_t = t_list[0]
    for i, t_i in enumerate(t_list):
        if i > 0:
            dt = t_i - prev_t
            prev_t = t_i
            decay = _exp(-beta * dt)
            prev_one_plus_r = 1.0 + r
            if return_grad:
                d_beta = decay * (d_beta - dt * prev_one_plus_r)
            r = decay * prev_one_plus_r

        lam = mu + alpha * r
        if lam <= 0.0:
            return (-np.inf, np.zeros(3, dtype=np.float64)) if return_grad else -np.inf
        log_sum += _log(lam)
        if return_grad:
            inv_lam = 1.0 / lam
            g_mu += inv_lam
            g_alpha += r * inv_lam
            g_beta += alpha * d_beta * inv_lam

    rem = horizon - ts
    exp_rem = np.exp(-beta * rem)
    one_minus_exp = -np.expm1(-beta * rem)
    s_int = float(np.sum(one_minus_exp))
    ll = log_sum - mu * horizon - (alpha / beta) * s_int

    if not return_grad:
        return float(ll)

    s_beta = float(np.sum(rem * exp_rem))
    g_mu -= horizon
    g_alpha -= s_int / beta
    g_beta += alpha * (s_int / (beta * beta) - s_beta / beta)
    return float(ll), np.array([g_mu, g_alpha, g_beta], dtype=np.float64)


def bivariate_hawkes_loglik(
    events: np.ndarray,
    event_types: np.ndarray,
    horizon: float,
    mu: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray | float,
    return_grad: bool = False,
) -> float | tuple[float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Exact recursive O(N) log-likelihood (and optional gradients) for M-variate Hawkes.

    Returns:
        ll if return_grad is False, else (ll, (grad_mu, grad_alpha, grad_beta)).
    """
    params = MultivariateHawkesParams(mu=mu, alpha=alpha, beta=beta)
    params.validate()
    dim = params.dim
    ts = np.asarray(events, dtype=np.float64)
    marks = np.asarray(event_types, dtype=np.int64)

    if ts.ndim != 1 or marks.shape != ts.shape:
        raise ValueError("events and event_types must be 1D arrays of equal length")
    if horizon <= 0.0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if ts.size > 0:
        if ts[0] < 0.0 or ts[-1] > horizon or np.any(np.diff(ts) < 0.0):
            raise ValueError("events must be sorted and within [0, horizon]")
        if np.any(marks < 0) or np.any(marks >= dim):
            raise ValueError(f"event_types must be in [0, {dim - 1}]")

    n = ts.size
    mu_vec = params.mu
    alpha_mat = params.alpha
    beta_mat = params.beta

    if n == 0:
        ll = float(-horizon * np.sum(mu_vec))
        if not return_grad:
            return ll
        return ll, (
            np.full(dim, -horizon, dtype=np.float64),
            np.zeros((dim, dim), dtype=np.float64),
            np.zeros((dim, dim), dtype=np.float64),
        )

    r = np.zeros((dim, dim), dtype=np.float64)
    d_beta = np.zeros((dim, dim), dtype=np.float64)
    log_sum = 0.0
    g_mu = np.zeros(dim, dtype=np.float64)
    g_alpha = np.zeros((dim, dim), dtype=np.float64)
    g_beta = np.zeros((dim, dim), dtype=np.float64)

    if dim == 2:
        _exp = math.exp
        _log = math.log
        mu0, mu1 = float(mu_vec[0]), float(mu_vec[1])
        a00, a01 = float(alpha_mat[0, 0]), float(alpha_mat[0, 1])
        a10, a11 = float(alpha_mat[1, 0]), float(alpha_mat[1, 1])
        b00, b01 = float(beta_mat[0, 0]), float(beta_mat[0, 1])
        b10, b11 = float(beta_mat[1, 0]), float(beta_mat[1, 1])
        r00 = r01 = r10 = r11 = 0.0
        d00 = d01 = d10 = d11 = 0.0
        gm0 = gm1 = 0.0
        ga00 = ga01 = ga10 = ga11 = 0.0
        gb00 = gb01 = gb10 = gb11 = 0.0
        t_list = ts.tolist()
        m_list = marks.tolist()
        prev_t = t_list[0]
        for k in range(n):
            if k > 0:
                t_k = t_list[k]
                dt = t_k - prev_t
                prev_t = t_k
                e00 = _exp(-b00 * dt)
                e01 = _exp(-b01 * dt)
                e10 = _exp(-b10 * dt)
                e11 = _exp(-b11 * dt)
                if return_grad:
                    d00 = e00 * (d00 - dt * r00)
                    d01 = e01 * (d01 - dt * r01)
                    d10 = e10 * (d10 - dt * r10)
                    d11 = e11 * (d11 - dt * r11)
                r00 *= e00
                r01 *= e01
                r10 *= e10
                r11 *= e11
            if m_list[k] == 0:
                lam_c = mu0 + a00 * r00 + a01 * r01
                if lam_c <= 0.0:
                    zero_g = (
                        np.zeros(2, dtype=np.float64),
                        np.zeros((2, 2), dtype=np.float64),
                        np.zeros((2, 2), dtype=np.float64),
                    )
                    return (-np.inf, zero_g) if return_grad else -np.inf
                log_sum += _log(lam_c)
                if return_grad:
                    inv = 1.0 / lam_c
                    gm0 += inv
                    ga00 += r00 * inv
                    ga01 += r01 * inv
                    gb00 += a00 * d00 * inv
                    gb01 += a01 * d01 * inv
                r00 += 1.0
                r10 += 1.0
            else:
                lam_c = mu1 + a10 * r10 + a11 * r11
                if lam_c <= 0.0:
                    zero_g = (
                        np.zeros(2, dtype=np.float64),
                        np.zeros((2, 2), dtype=np.float64),
                        np.zeros((2, 2), dtype=np.float64),
                    )
                    return (-np.inf, zero_g) if return_grad else -np.inf
                log_sum += _log(lam_c)
                if return_grad:
                    inv = 1.0 / lam_c
                    gm1 += inv
                    ga10 += r10 * inv
                    ga11 += r11 * inv
                    gb10 += a10 * d10 * inv
                    gb11 += a11 * d11 * inv
                r01 += 1.0
                r11 += 1.0
        g_mu[0], g_mu[1] = gm0, gm1
        g_alpha[0, 0], g_alpha[0, 1] = ga00, ga01
        g_alpha[1, 0], g_alpha[1, 1] = ga10, ga11
        g_beta[0, 0], g_beta[0, 1] = gb00, gb01
        g_beta[1, 0], g_beta[1, 1] = gb10, gb11
    else:
        for k in range(n):
            if k > 0:
                dt = float(ts[k] - ts[k - 1])
                decay = np.exp(-beta_mat * dt)
                if return_grad:
                    d_beta = decay * (d_beta - dt * r)
                r = decay * r

            c = int(marks[k])
            lam_c = float(mu_vec[c] + np.dot(alpha_mat[c], r[c]))
            if lam_c <= 0.0:
                zero_g = (
                    np.zeros(dim, dtype=np.float64),
                    np.zeros((dim, dim), dtype=np.float64),
                    np.zeros((dim, dim), dtype=np.float64),
                )
                return (-np.inf, zero_g) if return_grad else -np.inf

            log_sum += float(np.log(lam_c))
            if return_grad:
                inv_lam = 1.0 / lam_c
                g_mu[c] += inv_lam
                g_alpha[c] += r[c] * inv_lam
                g_beta[c] += alpha_mat[c] * d_beta[c] * inv_lam

            r[:, c] += 1.0

    rem = horizon - ts
    # Integral contribution grouped by triggering mark column c_k.
    integral = float(horizon * np.sum(mu_vec))
    if return_grad:
        g_mu -= horizon

    for c in range(dim):
        rem_c = rem[marks == c]
        if rem_c.size == 0:
            continue
        b_col = beta_mat[:, c : c + 1]
        a_col = alpha_mat[:, c]
        exp_c = np.exp(-b_col * rem_c[None, :])
        one_minus_c = -np.expm1(-b_col * rem_c[None, :])
        s_col = np.sum(one_minus_c, axis=1)
        integral += float(np.sum((a_col / b_col[:, 0]) * s_col))
        if return_grad:
            s_beta_col = np.sum(rem_c[None, :] * exp_c, axis=1)
            g_alpha[:, c] -= s_col / b_col[:, 0]
            g_beta[:, c] += a_col * (
                s_col / (b_col[:, 0] ** 2) - s_beta_col / b_col[:, 0]
            )

    ll = log_sum - integral
    if not return_grad:
        return float(ll)
    return float(ll), (g_mu, g_alpha, g_beta)


def torch_bivariate_hawkes_loglik(
    events: np.ndarray,
    event_types: np.ndarray,
    horizon: float,
    mu: Any,
    alpha: Any,
    beta: Any,
) -> Any:
    """Optional PyTorch CPU recursive O(N) log-likelihood for autograd checks."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is not installed in this environment")

    mu_t = torch.as_tensor(mu, dtype=torch.float64)
    alpha_t = torch.as_tensor(alpha, dtype=torch.float64)
    beta_raw = torch.as_tensor(beta, dtype=torch.float64)
    dim = int(mu_t.numel())
    if beta_raw.ndim == 0:
        beta_t = beta_raw.expand(dim, dim)
    elif beta_raw.ndim == 1:
        beta_t = beta_raw[:, None].expand(dim, dim)
    else:
        beta_t = beta_raw

    ts = torch.as_tensor(events, dtype=torch.float64)
    marks = np.asarray(event_types, dtype=np.int64)
    n = int(ts.numel())
    if n == 0:
        return -horizon * torch.sum(mu_t)

    r = torch.zeros((dim, dim), dtype=torch.float64)
    log_terms = []
    for k in range(n):
        if k > 0:
            dt = ts[k] - ts[k - 1]
            r = r * torch.exp(-beta_t * dt)
        c = int(marks[k])
        lam_c = mu_t[c] + torch.dot(alpha_t[c], r[c])
        log_terms.append(torch.log(lam_c))
        add = torch.zeros((dim, dim), dtype=torch.float64)
        add[:, c] = 1.0
        r = r + add

    log_sum = torch.stack(log_terms).sum()
    marks_t = torch.as_tensor(marks, dtype=torch.long)
    rem = horizon - ts
    # Gather column beta[:, c_k] and alpha[:, c_k] for each event k.
    a_k = alpha_t[:, marks_t]
    b_k = beta_t[:, marks_t]
    int_terms = (a_k / b_k) * (-torch.expm1(-b_k * rem[None, :]))
    return log_sum - horizon * torch.sum(mu_t) - torch.sum(int_terms)


def _lbfgs_minimize(
    fn_and_grad: Any,
    x0: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-6,
    memory: int = 10,
) -> tuple[np.ndarray, float, bool]:
    """Pure-NumPy box-clipped L-BFGS minimizer with Armijo backtracking."""
    x = np.clip(np.asarray(x0, dtype=np.float64), lower, upper)
    f, g = fn_and_grad(x)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    converged = False
    for _ in range(max_iter):
        proj_g = np.where(
            ((x <= lower) & (g > 0.0)) | ((x >= upper) & (g < 0.0)), 0.0, g
        )
        if not np.all(np.isfinite(g)):
            break
        if float(np.max(np.abs(proj_g))) < tol:
            converged = True
            break

        # Two-loop recursion for H_k * g_k.
        q = g.copy()
        k_len = len(s_hist)
        alphas = np.zeros(k_len, dtype=np.float64)
        for i in range(k_len - 1, -1, -1):
            alphas[i] = rho_hist[i] * float(np.dot(s_hist[i], q))
            q = q - alphas[i] * y_hist[i]

        if k_len > 0:
            yy = float(np.dot(y_hist[-1], y_hist[-1]))
            sy = float(np.dot(s_hist[-1], y_hist[-1]))
            gamma = sy / max(yy, 1e-18)
        else:
            gamma = 1.0 / max(float(np.linalg.norm(g)), 1.0)
        r = gamma * q
        for i in range(k_len):
            beta_i = rho_hist[i] * float(np.dot(y_hist[i], r))
            r = r + s_hist[i] * (alphas[i] - beta_i)

        d = -r
        if float(np.dot(g, d)) >= 0.0:
            d = -g

        # Backtracking line search with box clipping.
        step = 1.0
        accepted = False
        f_new = f
        g_new = g
        x_new = x
        for _ls in range(30):
            cand = np.clip(x + step * d, lower, upper)
            dx = cand - x
            dir_deriv = float(np.dot(g, dx))
            if dir_deriv >= 0.0:
                step *= 0.5
                continue
            fc, gc = fn_and_grad(cand)
            if np.isfinite(fc) and np.all(np.isfinite(gc)) and fc <= f + 1e-4 * dir_deriv:
                x_new, f_new, g_new = cand, fc, gc
                accepted = True
                break
            step *= 0.5

        if not accepted:
            break

        s = x_new - x
        y = g_new - g
        sy = float(np.dot(s, y))
        sn = float(np.linalg.norm(s))
        yn = float(np.linalg.norm(y))
        if sy > 1e-12 * max(sn * yn, 1e-12):
            if len(s_hist) == memory:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / sy)

        x, f, g = x_new, f_new, g_new
        if abs(sn) < 1e-12:
            converged = True
            break

    return x, float(f), converged


@dataclass(frozen=True)
class HawkesFitResult:
    """Result of Hawkes process maximum likelihood estimation."""

    mu: np.ndarray | float
    alpha: np.ndarray | float
    beta: np.ndarray | float
    log_likelihood: float
    spectral_radius: float
    is_stable: bool
    converged: bool
    n_events: int


def fit_univariate_hawkes_mle(
    events: np.ndarray,
    horizon: float,
    n_starts: int = 3,
    max_iter: int = 200,
) -> HawkesFitResult:
    """Fit a univariate exponential Hawkes process by exact recursive O(N) MLE."""
    ts = np.asarray(events, dtype=np.float64)
    n = ts.size
    if n < 5:
        raise ValueError(f"Need at least 5 events for MLE, got {n}")

    rate = n / horizon
    starts = [
        np.array([0.5 * rate, 0.4 * 2.0, 2.0]),
        np.array([0.3 * rate, 0.6 * 1.0, 1.0]),
        np.array([0.7 * rate, 0.3 * 4.0, 4.0]),
    ][: max(1, n_starts)]

    lower = np.full(3, -10.0, dtype=np.float64)
    upper = np.full(3, 6.0, dtype=np.float64)

    def nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        mu, alpha, beta = np.exp(theta)
        ll, g = univariate_hawkes_loglik(ts, horizon, mu, alpha, beta, return_grad=True)
        if not np.isfinite(ll):
            return np.inf, np.zeros(3, dtype=np.float64)
        # Scale by 1/n for well-conditioned L-BFGS curvature.
        return float(-ll / n), -(g * np.exp(theta)) / n

    best_nll = np.inf
    best_params = starts[0]
    best_conv = False

    for p0 in starts:
        theta0 = np.log(np.maximum(p0, 1e-4))
        theta_hat, nll_hat, conv = _lbfgs_minimize(
            nll_and_grad, theta0, lower=lower, upper=upper, max_iter=max_iter
        )
        if nll_hat < best_nll:
            best_nll = nll_hat
            best_params = np.exp(theta_hat)
            best_conv = conv

    mu_hat, alpha_hat, beta_hat = [float(v) for v in best_params]
    ratio = alpha_hat / beta_hat
    return HawkesFitResult(
        mu=mu_hat,
        alpha=alpha_hat,
        beta=beta_hat,
        log_likelihood=float(-best_nll * n),
        spectral_radius=float(ratio),
        is_stable=bool(ratio < 1.0),
        converged=bool(best_conv),
        n_events=int(n),
    )


def fit_bivariate_hawkes_mle(
    events: np.ndarray,
    event_types: np.ndarray,
    horizon: float,
    shared_beta: bool = True,
    n_starts: int = 3,
    max_iter: int = 250,
) -> HawkesFitResult:
    """Fit a bivariate exponential Hawkes process by exact recursive O(N) MLE.

    Args:
        shared_beta: When True (default, 7 params), fit a common decay beta across
            all excitation kernels for well-conditioned recovery. When False (10 params),
            fit a full 2x2 beta matrix.
    """
    ts = np.asarray(events, dtype=np.float64)
    marks = np.asarray(event_types, dtype=np.int64)
    n = ts.size
    if n < 20:
        raise ValueError(f"Need at least 20 events for bivariate MLE, got {n}")

    dim = 2
    counts = np.bincount(marks, minlength=dim).astype(np.float64)
    rates = np.maximum(counts / horizon, 1e-3)

    if shared_beta:
        n_params = 7
        starts = [
            np.array([0.45 * rates[0], 0.45 * rates[1], 1.2, 0.3, 0.3, 1.2, 3.0]),
            np.array([0.6 * rates[0], 0.6 * rates[1], 0.6, 0.2, 0.2, 0.6, 2.0]),
            np.array([0.35 * rates[0], 0.35 * rates[1], 1.5, 0.5, 0.5, 1.5, 4.0]),
        ][: max(1, n_starts)]
    else:
        n_params = 10
        starts = [
            np.array([0.45 * rates[0], 0.45 * rates[1], 1.2, 0.3, 0.3, 1.2, 3.0, 3.0, 3.0, 3.0]),
            np.array([0.6 * rates[0], 0.6 * rates[1], 0.6, 0.2, 0.2, 0.6, 2.0, 2.5, 2.5, 2.0]),
            np.array([0.35 * rates[0], 0.35 * rates[1], 1.5, 0.5, 0.5, 1.5, 4.0, 3.5, 3.5, 4.0]),
        ][: max(1, n_starts)]

    lower = np.full(n_params, -10.0, dtype=np.float64)
    upper = np.full(n_params, 6.0, dtype=np.float64)

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.exp(theta)
        mu_v = p[:2]
        a_m = p[2:6].reshape(2, 2)
        if shared_beta:
            b_m = np.full((2, 2), float(p[6]), dtype=np.float64)
        else:
            b_m = p[6:10].reshape(2, 2)
        return mu_v, a_m, b_m

    def nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        mu_v, a_m, b_m = unpack(theta)
        ll, (g_mu, g_a, g_b) = bivariate_hawkes_loglik(
            ts, marks, horizon, mu_v, a_m, b_m, return_grad=True
        )
        if not np.isfinite(ll):
            return np.inf, np.zeros(n_params, dtype=np.float64)
        if shared_beta:
            g_flat = np.concatenate([g_mu, g_a.ravel(), [float(np.sum(g_b))]])
        else:
            g_flat = np.concatenate([g_mu, g_a.ravel(), g_b.ravel()])
        return float(-ll / n), -(g_flat * np.exp(theta)) / n

    best_nll = np.inf
    best_theta = np.log(starts[0])
    best_conv = False

    for p0 in starts:
        theta0 = np.log(np.maximum(p0, 1e-4))
        theta_hat, nll_hat, conv = _lbfgs_minimize(
            nll_and_grad, theta0, lower=lower, upper=upper, max_iter=max_iter
        )
        if nll_hat < best_nll:
            best_nll = nll_hat
            best_theta = theta_hat
            best_conv = conv

    mu_hat, a_hat, b_hat = unpack(best_theta)
    rho = spectral_radius(a_hat, b_hat)
    return HawkesFitResult(
        mu=mu_hat,
        alpha=a_hat,
        beta=b_hat,
        log_likelihood=float(-best_nll * n),
        spectral_radius=float(rho),
        is_stable=bool(rho < 1.0),
        converged=bool(best_conv),
        n_events=int(n),
    )


@dataclass(frozen=True)
class LOBSimulation:
    """Synthetic multi-level Limit Order Book snapshot series driven by Hawkes flow."""

    timestamps: np.ndarray
    event_types: np.ndarray
    action_types: np.ndarray
    bid_prices: np.ndarray
    bid_sizes: np.ndarray
    ask_prices: np.ndarray
    ask_sizes: np.ndarray
    tick_size: float
    midprice: np.ndarray
    spread_ticks: np.ndarray
    obi_l1: np.ndarray
    obi_ml: np.ndarray
    microprice: np.ndarray
    microprice_skew: np.ndarray
    weighted_microprice_ml: np.ndarray
    ofi_l1: np.ndarray
    ofi_ml: np.ndarray
    ofi_l1_rolling: np.ndarray
    ofi_ml_rolling: np.ndarray
    ofi_window: int


def compute_ofi(
    bid_prices: np.ndarray,
    bid_sizes: np.ndarray,
    ask_prices: np.ndarray,
    ask_sizes: np.ndarray,
    level_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Cont-Kukanov-Stoikov Order Flow Imbalance (L1 and multi-level)."""
    n, n_levels = bid_prices.shape
    if level_weights is None:
        w = np.exp(-0.5 * np.arange(n_levels, dtype=np.float64))
        w = w / np.sum(w)
    else:
        w = np.asarray(level_weights, dtype=np.float64)
        w = w / np.sum(w)

    ofi_levels = np.zeros((n, n_levels), dtype=np.float64)
    if n > 1:
        pb_prev = bid_prices[:-1]
        pb_curr = bid_prices[1:]
        qb_prev = bid_sizes[:-1]
        qb_curr = bid_sizes[1:]

        pa_prev = ask_prices[:-1]
        pa_curr = ask_prices[1:]
        qa_prev = ask_sizes[:-1]
        qa_curr = ask_sizes[1:]

        bid_flow = (
            (pb_curr >= pb_prev).astype(np.float64) * qb_curr
            - (pb_curr <= pb_prev).astype(np.float64) * qb_prev
        )
        ask_flow = (
            (pa_curr <= pa_prev).astype(np.float64) * qa_curr
            - (pa_curr >= pa_prev).astype(np.float64) * qa_prev
        )
        ofi_levels[1:] = bid_flow - ask_flow

    ofi_l1 = ofi_levels[:, 0]
    ofi_ml = ofi_levels @ w
    return ofi_l1, ofi_ml


def _rolling_sum(arr: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal trailing rolling sum."""
    if window <= 1:
        return arr.copy()
    cs = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
    out = np.empty_like(arr, dtype=np.float64)
    n = arr.size
    for i in range(n):
        start = max(0, i - window + 1)
        out[i] = cs[i + 1] - cs[start]
    return out


def simulate_hawkes_lob(
    horizon: float = 1500.0,
    mu: np.ndarray | None = None,
    alpha: np.ndarray | None = None,
    beta: np.ndarray | float = 3.2,
    n_levels: int = 5,
    tick_size: float = 0.01,
    init_mid: float = 100.0,
    base_depth: float = 12.0,
    p_market: float = 0.50,
    p_limit: float = 0.30,
    ofi_window: int = 10,
    rng: np.random.Generator | int | None = 42,
) -> LOBSimulation:
    """Generate a synthetic multi-level LOB driven by bivariate Hawkes order flow.

    Hawkes marks:
        0 = buy-side order-flow pressure (market buy / bid add / ask cancel)
        1 = sell-side order-flow pressure (market sell / ask add / bid cancel)
    """
    if mu is None:
        mu = np.array([0.8, 0.8], dtype=np.float64)
    if alpha is None:
        alpha = np.array([[1.6, 0.4], [0.4, 1.6]], dtype=np.float64)
    if n_levels < 2:
        raise ValueError(f"n_levels must be >= 2, got {n_levels}")
    if p_market + p_limit > 1.0 or p_market < 0.0 or p_limit < 0.0:
        raise ValueError("Require p_market >= 0, p_limit >= 0, p_market + p_limit <= 1")

    gen = np.random.default_rng(rng)
    events, event_types = simulate_bivariate_hawkes(
        mu=mu, alpha=alpha, beta=beta, horizon=horizon, rng=gen
    )
    n = events.size
    if n < 50:
        raise RuntimeError(f"Simulation produced too few events ({n}); increase horizon")

    bid_tick = int(round(init_mid / tick_size)) - 1
    ask_tick = bid_tick + 2
    bid_q = np.array(
        [max(2.0, base_depth * (1.0 + 0.15 * l)) for l in range(n_levels)],
        dtype=np.float64,
    )
    ask_q = np.array(
        [max(2.0, base_depth * (1.0 + 0.15 * l)) for l in range(n_levels)],
        dtype=np.float64,
    )

    bid_prices = np.empty((n, n_levels), dtype=np.float64)
    bid_sizes = np.empty((n, n_levels), dtype=np.float64)
    ask_prices = np.empty((n, n_levels), dtype=np.float64)
    ask_sizes = np.empty((n, n_levels), dtype=np.float64)
    action_types = np.empty(n, dtype=np.int64)  # 0=mkt, 1=limit, 2=cancel

    offsets = np.arange(n_levels, dtype=np.float64)
    level_probs = np.exp(-0.7 * offsets)
    level_probs = level_probs / np.sum(level_probs)

    def _consume_ask(qty: float) -> None:
        nonlocal ask_tick, ask_q
        remaining = qty
        while remaining > 0.0:
            if ask_q[0] > remaining:
                ask_q[0] -= remaining
                remaining = 0.0
            else:
                remaining -= ask_q[0]
                ask_tick += 1
                ask_q = np.roll(ask_q, -1)
                ask_q[-1] = float(gen.gamma(shape=4.0, scale=base_depth * 0.35))

    def _consume_bid(qty: float) -> None:
        nonlocal bid_tick, bid_q
        remaining = qty
        while remaining > 0.0:
            if bid_q[0] > remaining:
                bid_q[0] -= remaining
                remaining = 0.0
            else:
                remaining -= bid_q[0]
                bid_tick -= 1
                bid_q = np.roll(bid_q, -1)
                bid_q[-1] = float(gen.gamma(shape=4.0, scale=base_depth * 0.35))

    for k in range(n):
        side = int(event_types[k])
        u = float(gen.random())
        # Mild spread-tightening when spread opens beyond 2 ticks.
        spread = ask_tick - bid_tick
        if spread > 2 and gen.random() < 0.30:
            if side == 0:
                bid_tick += 1
                bid_q = np.roll(bid_q, 1)
                bid_q[0] = float(gen.gamma(shape=3.0, scale=base_depth * 0.25))
            else:
                ask_tick -= 1
                ask_q = np.roll(ask_q, 1)
                ask_q[0] = float(gen.gamma(shape=3.0, scale=base_depth * 0.25))

        if u < p_market:
            action_types[k] = 0
            qty = float(gen.gamma(shape=2.5, scale=2.6))
            if side == 0:
                _consume_ask(qty)
            else:
                _consume_bid(qty)
        elif u < p_market + p_limit:
            action_types[k] = 1
            lvl = int(gen.choice(n_levels, p=level_probs))
            qty = float(gen.gamma(shape=2.5, scale=2.2))
            if side == 0:
                bid_q[lvl] += qty
            else:
                ask_q[lvl] += qty
        else:
            action_types[k] = 2
            lvl = int(gen.choice(n_levels, p=level_probs))
            qty = float(gen.gamma(shape=2.0, scale=1.8))
            if side == 0:
                if lvl == 0 and qty >= ask_q[0]:
                    _consume_ask(ask_q[0])
                else:
                    ask_q[lvl] = max(0.5, ask_q[lvl] - qty)
            else:
                if lvl == 0 and qty >= bid_q[0]:
                    _consume_bid(bid_q[0])
                else:
                    bid_q[lvl] = max(0.5, bid_q[lvl] - qty)

        # Background mean-reverting replenishment keeps resting liquidity bounded.
        bid_q = np.maximum(0.5, bid_q + 0.08 * (base_depth * (1.0 + 0.15 * offsets) - bid_q))
        ask_q = np.maximum(0.5, ask_q + 0.08 * (base_depth * (1.0 + 0.15 * offsets) - ask_q))

        bid_prices[k] = (bid_tick - offsets) * tick_size
        ask_prices[k] = (ask_tick + offsets) * tick_size
        bid_sizes[k] = bid_q
        ask_sizes[k] = ask_q

    mid = 0.5 * (bid_prices[:, 0] + ask_prices[:, 0])
    spread_ticks = (ask_prices[:, 0] - bid_prices[:, 0]) / tick_size

    q_b1 = bid_sizes[:, 0]
    q_a1 = ask_sizes[:, 0]
    denom_l1 = q_b1 + q_a1
    obi_l1 = (q_b1 - q_a1) / denom_l1

    w = np.exp(-0.5 * offsets)
    w = w / np.sum(w)
    wb = bid_sizes @ w
    wa = ask_sizes @ w
    obi_ml = (wb - wa) / (wb + wa)

    microprice = (q_b1 * ask_prices[:, 0] + q_a1 * bid_prices[:, 0]) / denom_l1
    microprice_skew = (microprice - mid) / tick_size

    wp_ask = (ask_sizes * ask_prices) @ w
    wp_bid = (bid_sizes * bid_prices) @ w
    # Weighted microprice across levels weights opposite-side average price by queue share.
    weighted_microprice_ml = (wp_ask / wa * wb + wp_bid / wb * wa) / (wb + wa)

    ofi_l1, ofi_ml = compute_ofi(bid_prices, bid_sizes, ask_prices, ask_sizes, w)
    ofi_l1_rolling = _rolling_sum(ofi_l1, ofi_window)
    ofi_ml_rolling = _rolling_sum(ofi_ml, ofi_window)

    return LOBSimulation(
        timestamps=events,
        event_types=event_types,
        action_types=action_types,
        bid_prices=bid_prices,
        bid_sizes=bid_sizes,
        ask_prices=ask_prices,
        ask_sizes=ask_sizes,
        tick_size=float(tick_size),
        midprice=mid,
        spread_ticks=spread_ticks,
        obi_l1=obi_l1,
        obi_ml=obi_ml,
        microprice=microprice,
        microprice_skew=microprice_skew,
        weighted_microprice_ml=weighted_microprice_ml,
        ofi_l1=ofi_l1,
        ofi_ml=ofi_ml,
        ofi_l1_rolling=ofi_l1_rolling,
        ofi_ml_rolling=ofi_ml_rolling,
        ofi_window=int(ofi_window),
    )


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC AUC handling ties via average ranks."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return 0.5

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    n = s_sorted.size
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1

    inv_ranks = np.empty_like(ranks)
    inv_ranks[order] = ranks
    sum_pos_ranks = float(np.sum(inv_ranks[y == 1]))
    return float((sum_pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared probability error."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray, reference: float | None = None) -> float:
    """R^2 relative to sample mean (default) or an explicit reference (e.g., 0.0)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y - p) ** 2))
    ref = float(np.mean(y)) if reference is None else float(reference)
    ss_tot = float(np.sum((y - ref) ** 2))
    if ss_tot == 0.0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _fit_ridge(x_train: np.ndarray, y_train: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, float]:
    """Closed-form L2 ridge regression with unpenalized intercept."""
    x_mean = np.mean(x_train, axis=0)
    y_mean = float(np.mean(y_train))
    xc = x_train - x_mean
    yc = y_train - y_mean
    gram = xc.T @ xc + l2 * np.eye(x_train.shape[1], dtype=np.float64)
    w = np.linalg.solve(gram, xc.T @ yc)
    b = y_mean - float(np.dot(x_mean, w))
    return w, b


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _fit_logistic(
    x_train: np.ndarray, y_train: np.ndarray, l2: float = 1.0, max_iter: int = 30
) -> tuple[np.ndarray, float]:
    """L2-regularized logistic regression via exact damped Newton (IRLS)."""
    n, d = x_train.shape
    xa = np.hstack([np.ones((n, 1), dtype=np.float64), x_train])
    params = np.zeros(d + 1, dtype=np.float64)
    reg = np.eye(d + 1, dtype=np.float64) * l2
    reg[0, 0] = 0.0

    for _ in range(max_iter):
        p = _sigmoid(xa @ params)
        grad = xa.T @ (p - y_train) + reg @ params
        w_diag = np.maximum(p * (1.0 - p), 1e-8)
        hess = (xa.T * w_diag) @ xa + reg + 1e-9 * np.eye(d + 1, dtype=np.float64)
        step = np.linalg.solve(hess, grad)
        params = params - step
        if float(np.max(np.abs(step))) < 1e-7:
            break

    return params[1:], float(params[0])


@dataclass(frozen=True)
class PredictionEvaluation:
    """Strictly out-of-sample LOB midprice direction and return evaluation."""

    horizon_events: int
    n_train: int
    n_test: int
    purge_gap: int
    positive_rate_test: float
    logistic_auc: float
    baseline_auc: float
    logistic_brier: float
    baseline_brier: float
    logistic_accuracy: float
    majority_accuracy: float
    ridge_r2_vs_mean: float
    ridge_r2_vs_zero: float
    zero_r2_vs_mean: float
    ridge_rmse: float
    zero_rmse: float
    conditional_auc_nonzero: float
    n_test_nonzero: int


def evaluate_midprice_prediction(
    lob: LOBSimulation,
    horizon_events: int = 5,
    train_frac: float = 0.70,
    l2_logistic: float = 10.0,
    l2_ridge: float = 10.0,
) -> PredictionEvaluation:
    """Evaluate strictly out-of-sample short-horizon midprice prediction.

    Uses a chronological split with a purge gap >= horizon_events to prevent
    overlapping target windows across train and test sets. Feature scaling is
    fitted strictly on the training split.
    """
    if horizon_events < 1:
        raise ValueError(f"horizon_events must be >= 1, got {horizon_events}")
    n_total = lob.midprice.size
    usable = n_total - horizon_events
    if usable < 100:
        raise ValueError(f"Too few usable samples ({usable}) for horizon={horizon_events}")

    features = np.column_stack(
        [
            lob.obi_l1[:usable],
            lob.obi_ml[:usable],
            lob.microprice_skew[:usable],
            lob.ofi_l1[:usable],
            lob.ofi_l1_rolling[:usable],
            lob.ofi_ml_rolling[:usable],
            lob.spread_ticks[:usable],
        ]
    )
    delta_mid = (lob.midprice[horizon_events:] - lob.midprice[:usable]) / lob.tick_size
    y_dir = (delta_mid > 0.0).astype(np.int64)

    purge_gap = max(horizon_events, lob.ofi_window)
    train_end = int(usable * train_frac)
    test_start = train_end + purge_gap
    if train_end < 50 or usable - test_start < 50:
        raise ValueError(
            f"Insufficient split sizes: train_end={train_end}, "
            f"test_size={usable - test_start}"
        )

    x_tr_raw = features[:train_end]
    x_te_raw = features[test_start:]
    y_tr_dir = y_dir[:train_end]
    y_te_dir = y_dir[test_start:]
    y_tr_ret = delta_mid[:train_end]
    y_te_ret = delta_mid[test_start:]

    mean = np.mean(x_tr_raw, axis=0)
    std = np.std(x_tr_raw, axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    x_tr = (x_tr_raw - mean) / std
    x_te = (x_te_raw - mean) / std

    # Logistic direction classifier vs constant train-prior / majority baseline.
    w_log, b_log = _fit_logistic(x_tr, y_tr_dir.astype(np.float64), l2=l2_logistic)
    prob_te = _sigmoid(x_te @ w_log + b_log)
    prior_tr = float(np.mean(y_tr_dir))
    base_prob = np.full_like(prob_te, prior_tr)

    maj_class = 1 if prior_tr >= 0.5 else 0
    maj_acc = float(np.mean(y_te_dir == maj_class))
    log_acc = float(np.mean((prob_te >= 0.5).astype(np.int64) == y_te_dir))

    # Ridge return regressor vs zero-return baseline.
    w_rid, b_rid = _fit_ridge(x_tr, y_tr_ret, l2=l2_ridge)
    pred_ret = x_te @ w_rid + b_rid
    zero_ret = np.zeros_like(y_te_ret)

    nz_mask = y_te_ret != 0.0
    n_nz = int(np.sum(nz_mask))
    if n_nz >= 20:
        cond_auc = roc_auc_score((y_te_ret[nz_mask] > 0.0).astype(np.int64), prob_te[nz_mask])
    else:
        cond_auc = 0.5

    return PredictionEvaluation(
        horizon_events=int(horizon_events),
        n_train=int(train_end),
        n_test=int(usable - test_start),
        purge_gap=int(purge_gap),
        positive_rate_test=float(np.mean(y_te_dir)),
        logistic_auc=roc_auc_score(y_te_dir, prob_te),
        baseline_auc=roc_auc_score(y_te_dir, base_prob),
        logistic_brier=brier_score(y_te_dir, prob_te),
        baseline_brier=brier_score(y_te_dir, base_prob),
        logistic_accuracy=log_acc,
        majority_accuracy=maj_acc,
        ridge_r2_vs_mean=r2_score(y_te_ret, pred_ret),
        ridge_r2_vs_zero=r2_score(y_te_ret, pred_ret, reference=0.0),
        zero_r2_vs_mean=r2_score(y_te_ret, zero_ret),
        ridge_rmse=float(np.sqrt(np.mean((y_te_ret - pred_ret) ** 2))),
        zero_rmse=float(np.sqrt(np.mean((y_te_ret - zero_ret) ** 2))),
        conditional_auc_nonzero=cond_auc,
        n_test_nonzero=n_nz,
    )


def run_benchmark(seed: int = 42) -> str:
    """Run Hawkes MLE recovery and synthetic LOB OOS prediction benchmarks.

    Returns a Markdown report using `### ` headings only.
    """
    lines: list[str] = []
    lines.append("### Hawkes Process & Synthetic LOB Benchmark")
    lines.append("")
    lines.append(f"**{DISCLAIMER}**")
    lines.append("")

    # 1. Univariate MLE parameter recovery
    u_true = UnivariateHawkesParams(mu=0.9, alpha=1.5, beta=2.5)
    u_horizon = 2500.0
    u_events = simulate_univariate_hawkes(
        u_true.mu, u_true.alpha, u_true.beta, u_horizon, rng=seed
    )
    u_fit = fit_univariate_hawkes_mle(u_events, u_horizon)
    lines.append("### Univariate Exponential Hawkes MLE Recovery")
    lines.append(
        f"- Events: `{u_events.size}` on `T={u_horizon:.0f}` "
        f"(true branching ratio `alpha/beta={u_true.branching_ratio:.3f}`, "
        f"fitted `{u_fit.spectral_radius:.3f}`, stable=`{u_fit.is_stable}`)"
    )
    lines.append(
        "| Parameter | True | MLE Estimate | Abs Error | Rel Error |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for name, tv, ev in [
        ("mu", u_true.mu, float(u_fit.mu)),
        ("alpha", u_true.alpha, float(u_fit.alpha)),
        ("beta", u_true.beta, float(u_fit.beta)),
    ]:
        err = abs(ev - tv)
        lines.append(
            f"| `{name}` | {tv:.4f} | {ev:.4f} | {err:.4f} | {100.0 * err / tv:.1f}% |"
        )
    lines.append("")

    # 2. Bivariate MLE parameter recovery (common decay beta)
    b_true = MultivariateHawkesParams(
        mu=np.array([0.8, 0.8]),
        alpha=np.array([[1.6, 0.4], [0.4, 1.6]]),
        beta=3.2,
    )
    b_horizon = 2000.0
    b_events, b_types = simulate_bivariate_hawkes(
        b_true.mu, b_true.alpha, b_true.beta, b_horizon, rng=seed + 1
    )
    b_fit = fit_bivariate_hawkes_mle(b_events, b_types, b_horizon, shared_beta=True)
    b_beta_hat = float(np.mean(b_fit.beta))
    lines.append("### Bivariate Exponential Hawkes MLE Recovery")
    lines.append(
        f"- Events: `{b_events.size}` on `T={b_horizon:.0f}` "
        f"(true `rho(A/beta)={b_true.spectral_radius:.3f}`, "
        f"fitted `{b_fit.spectral_radius:.3f}`, stable=`{b_fit.is_stable}`, "
        f"converged=`{b_fit.converged}`)"
    )
    lines.append("| Parameter | True | MLE Estimate | Abs Error |")
    lines.append("| --- | ---: | ---: | ---: |")
    rows = [
        ("mu_0", float(b_true.mu[0]), float(b_fit.mu[0])),
        ("mu_1", float(b_true.mu[1]), float(b_fit.mu[1])),
        ("alpha_00", float(b_true.alpha[0, 0]), float(b_fit.alpha[0, 0])),
        ("alpha_01", float(b_true.alpha[0, 1]), float(b_fit.alpha[0, 1])),
        ("alpha_10", float(b_true.alpha[1, 0]), float(b_fit.alpha[1, 0])),
        ("alpha_11", float(b_true.alpha[1, 1]), float(b_fit.alpha[1, 1])),
        ("beta", float(b_true.beta[0, 0]), b_beta_hat),
    ]
    for name, tv, ev in rows:
        lines.append(f"| `{name}` | {tv:.4f} | {ev:.4f} | {abs(ev - tv):.4f} |")
    lines.append("")

    # 3. Synthetic multi-level LOB OOS midprice prediction
    lob = simulate_hawkes_lob(horizon=2500.0, rng=seed + 2)
    lines.append("### Synthetic Multi-Level LOB Out-of-Sample Midprice Prediction")
    lines.append(
        f"- Snapshot events: `{lob.timestamps.size}`, levels/side: `{lob.bid_prices.shape[1]}`, "
        f"mean spread: `{float(np.mean(lob.spread_ticks)):.2f}` ticks, "
        f"mean |OBI_L1|: `{float(np.mean(np.abs(lob.obi_l1))):.3f}`, "
        f"OFI rolling window: `{lob.ofi_window}`"
    )
    lines.append(
        "- Split: chronological 70/30 with purge gap `>= max(horizon, ofi_window)`; "
        "scalers fit on train only."
    )
    lines.append(
        "| Horizon (ev) | P(up) | Logit AUC | Base AUC | Logit Brier | Base Brier | Ridge R² (mean) | Zero R² | Non-zero AUC |"
    )
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for h in (1, 5, 20, 50):
        ev = evaluate_midprice_prediction(lob, horizon_events=h)
        lines.append(
            f"| {ev.horizon_events} | {ev.positive_rate_test:.3f} | "
            f"{ev.logistic_auc:.3f} | {ev.baseline_auc:.3f} | "
            f"{ev.logistic_brier:.4f} | {ev.baseline_brier:.4f} | "
            f"{ev.ridge_r2_vs_mean:.4f} | {ev.zero_r2_vs_mean:.4f} | "
            f"{ev.conditional_auc_nonzero:.3f} |"
        )
    lines.append("")
    lines.append(
        f"- Optional PyTorch backend available: `{TORCH_AVAILABLE}` (CPU recursive O(N) log-likelihood)."
    )
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(run_benchmark())
