"""Stochastic volatility pricing, simulation, and volatility forecasting lab.

DISCLAIMER: Synthetic simulation for research only, not financial or trading advice.

Implements three CPU-only NumPy modules (designed to run with ``OMP_NUM_THREADS=1``):

1. Black-Scholes-Merton (BSM) exact European option pricing, analytical Greeks
   (Delta, Gamma, Vega, Theta, Rho), put-call parity check, central finite-difference
   Greeks parity check, and Newton-Raphson / Brent implied volatility solvers.
2. Heston stochastic volatility Monte Carlo simulation using both Lord-Koekkoek-van Dijk
   (2010) full-truncation Euler and Andersen (2008) quadratic-exponential (QE) schemes
   with antithetic variates and discrete-time martingale correction, generating an
   implied volatility smile/skew surface.
3. GARCH(1,1) stationary simulation, exact recursive Gaussian quasi-maximum likelihood
   estimation (QMLE) with analytical forward-sensitivity gradients and BFGS optimization,
   and out-of-sample 1-step-ahead volatility forecast comparison (QLIKE and MSE) against
   constant-variance and EWMA (RiskMetrics lambda=0.94) baselines.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

OptionType = Literal["call", "put"]
HestonScheme = Literal["full_truncation", "qe"]

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Standard normal distribution utilities (exact float64 via math.erfc)
# ---------------------------------------------------------------------------


def _erfc_scalar(x: float) -> float:
    return math.erfc(float(x))


_ERFC_UFUNC = np.frompyfunc(_erfc_scalar, 1, 1)


def norm_pdf(x: ArrayLike) -> float | NDArray[np.float64]:
    """Standard normal probability density function."""
    is_scalar = np.ndim(x) == 0
    arr = np.asarray(x, dtype=np.float64)
    val = _INV_SQRT2PI * np.exp(-0.5 * arr * arr)
    return float(val) if is_scalar else val


def norm_cdf(x: ArrayLike) -> float | NDArray[np.float64]:
    """Standard normal cumulative distribution function (exact float64 via math.erfc)."""
    if np.ndim(x) == 0:
        return 0.5 * math.erfc(-float(x) * _INV_SQRT2)
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float64)
    res = _ERFC_UFUNC(-arr * _INV_SQRT2)
    return 0.5 * np.asarray(res, dtype=np.float64)


def _norm_cdf_array_fast(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute norm_cdf for a 1D float64 array using math.erfc."""
    inv_s2 = _INV_SQRT2
    erfc = math.erfc
    return np.fromiter((0.5 * erfc(-v * inv_s2) for v in x), dtype=np.float64, count=x.size)


# ---------------------------------------------------------------------------
# 1. Black-Scholes-Merton exact pricing, Greeks, parity, and IV solvers
# ---------------------------------------------------------------------------


def _validate_option_type(option_type: str) -> OptionType:
    opt = option_type.lower()
    if opt not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    return opt  # type: ignore[return-value]


@dataclass(frozen=True)
class BSMGreeks:
    """European option price and first/second-order BSM Greeks.

    Conventions:
    - ``vega`` is per 1.0 unit of volatility (divide by 100 for per-1%-vol).
    - ``theta`` is annualized ``dV/dt = -dV/dT`` (divide by 365 for calendar day).
    - ``rho`` is per 1.0 unit of interest rate (divide by 100 for per-1%-rate).
    """

    price: float | NDArray[np.float64]
    delta: float | NDArray[np.float64]
    gamma: float | NDArray[np.float64]
    vega: float | NDArray[np.float64]
    theta: float | NDArray[np.float64]
    rho: float | NDArray[np.float64]


def _bsm_d1_d2(
    s: NDArray[np.float64],
    k: NDArray[np.float64],
    t: NDArray[np.float64],
    r: NDArray[np.float64],
    sigma: NDArray[np.float64],
    q: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    sqrt_t = np.sqrt(t)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (np.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2, sqrt_t


def bsm_price(
    spot: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    rate: ArrayLike,
    vol: ArrayLike,
    option_type: OptionType = "call",
    dividend_yield: ArrayLike = 0.0,
) -> float | NDArray[np.float64]:
    """Exact Black-Scholes-Merton European option price (supports scalars and arrays)."""
    opt = _validate_option_type(option_type)
    is_scalar = (
        np.ndim(spot) == 0
        and np.ndim(strike) == 0
        and np.ndim(time_to_expiry) == 0
        and np.ndim(rate) == 0
        and np.ndim(vol) == 0
        and np.ndim(dividend_yield) == 0
    )
    s, k, t, r, sigma, q = np.broadcast_arrays(
        np.asarray(spot, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(time_to_expiry, dtype=np.float64),
        np.asarray(rate, dtype=np.float64),
        np.asarray(vol, dtype=np.float64),
        np.asarray(dividend_yield, dtype=np.float64),
    )
    if np.any(s <= 0.0) or np.any(k <= 0.0):
        raise ValueError("spot and strike must be strictly positive")
    if np.any(t < 0.0):
        raise ValueError("time_to_expiry must be non-negative")
    if np.any(sigma < 0.0):
        raise ValueError("vol must be non-negative")

    disc_q = np.exp(-q * t)
    disc_r = np.exp(-r * t)
    regular = (t > 0.0) & (sigma > 0.0)

    out = np.empty(s.shape, dtype=np.float64)
    if np.any(~regular):
        if opt == "call":
            out[~regular] = np.maximum(s[~regular] * disc_q[~regular] - k[~regular] * disc_r[~regular], 0.0)
        else:
            out[~regular] = np.maximum(k[~regular] * disc_r[~regular] - s[~regular] * disc_q[~regular], 0.0)

    if np.any(regular):
        sr, kr, tr, rr, sigr, qr = s[regular], k[regular], t[regular], r[regular], sigma[regular], q[regular]
        d1, d2, _ = _bsm_d1_d2(sr, kr, tr, rr, sigr, qr)
        dqr, drr = disc_q[regular], disc_r[regular]
        if opt == "call":
            out[regular] = sr * dqr * norm_cdf(d1) - kr * drr * norm_cdf(d2)
        else:
            out[regular] = kr * drr * norm_cdf(-d2) - sr * dqr * norm_cdf(-d1)

    return float(out) if is_scalar else out


def bsm_greeks(
    spot: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    rate: ArrayLike,
    vol: ArrayLike,
    option_type: OptionType = "call",
    dividend_yield: ArrayLike = 0.0,
) -> BSMGreeks:
    """Analytical Black-Scholes-Merton price and Greeks (Delta, Gamma, Vega, Theta, Rho)."""
    opt = _validate_option_type(option_type)
    is_scalar = (
        np.ndim(spot) == 0
        and np.ndim(strike) == 0
        and np.ndim(time_to_expiry) == 0
        and np.ndim(rate) == 0
        and np.ndim(vol) == 0
        and np.ndim(dividend_yield) == 0
    )
    s, k, t, r, sigma, q = np.broadcast_arrays(
        np.asarray(spot, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(time_to_expiry, dtype=np.float64),
        np.asarray(rate, dtype=np.float64),
        np.asarray(vol, dtype=np.float64),
        np.asarray(dividend_yield, dtype=np.float64),
    )
    if np.any(s <= 0.0) or np.any(k <= 0.0):
        raise ValueError("spot and strike must be strictly positive")
    if np.any(t <= 0.0) or np.any(sigma <= 0.0):
        raise ValueError("time_to_expiry and vol must be strictly positive for analytical Greeks")

    disc_q = np.exp(-q * t)
    disc_r = np.exp(-r * t)
    d1, d2, sqrt_t = _bsm_d1_d2(s, k, t, r, sigma, q)
    nd1 = norm_cdf(d1)
    nd2 = norm_cdf(d2)
    pdf_d1 = norm_pdf(d1)

    common_gamma = disc_q * pdf_d1 / (s * sigma * sqrt_t)
    common_vega = s * disc_q * pdf_d1 * sqrt_t
    theta_diff = -s * disc_q * pdf_d1 * sigma / (2.0 * sqrt_t)

    if opt == "call":
        price = s * disc_q * nd1 - k * disc_r * nd2
        delta = disc_q * nd1
        theta = theta_diff - r * k * disc_r * nd2 + q * s * disc_q * nd1
        rho = k * t * disc_r * nd2
    else:
        n_md1 = norm_cdf(-d1)
        n_md2 = norm_cdf(-d2)
        price = k * disc_r * n_md2 - s * disc_q * n_md1
        delta = -disc_q * n_md1
        theta = theta_diff + r * k * disc_r * n_md2 - q * s * disc_q * n_md1
        rho = -k * t * disc_r * n_md2

    if is_scalar:
        return BSMGreeks(
            price=float(price),
            delta=float(delta),
            gamma=float(common_gamma),
            vega=float(common_vega),
            theta=float(theta),
            rho=float(rho),
        )
    return BSMGreeks(
        price=price,
        delta=delta,
        gamma=common_gamma,
        vega=common_vega,
        theta=theta,
        rho=rho,
    )


def put_call_parity_residual(
    spot: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    rate: ArrayLike,
    vol: ArrayLike,
    dividend_yield: ArrayLike = 0.0,
) -> float | NDArray[np.float64]:
    """Return ``(C - P) - (S*exp(-qT) - K*exp(-rT))`` under BSM pricing."""
    call = bsm_price(spot, strike, time_to_expiry, rate, vol, "call", dividend_yield)
    put = bsm_price(spot, strike, time_to_expiry, rate, vol, "put", dividend_yield)
    s = np.asarray(spot, dtype=np.float64)
    k = np.asarray(strike, dtype=np.float64)
    t = np.asarray(time_to_expiry, dtype=np.float64)
    r = np.asarray(rate, dtype=np.float64)
    q = np.asarray(dividend_yield, dtype=np.float64)
    res = (call - put) - (s * np.exp(-q * t) - k * np.exp(-r * t))
    return float(res) if np.ndim(res) == 0 else res


def bsm_greeks_fd(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    vol: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    rel_spot_bump: float = 1e-4,
    vol_bump: float = 1e-5,
    time_bump: float = 1e-5,
    rate_bump: float = 1e-5,
) -> BSMGreeks:
    """Central finite-difference BSM Greeks for parity checking analytical formulas."""
    opt = _validate_option_type(option_type)
    ds = spot * rel_spot_bump
    dt = min(time_bump, 0.25 * time_to_expiry)

    p0 = float(bsm_price(spot, strike, time_to_expiry, rate, vol, opt, dividend_yield))
    p_sp = float(bsm_price(spot + ds, strike, time_to_expiry, rate, vol, opt, dividend_yield))
    p_sm = float(bsm_price(spot - ds, strike, time_to_expiry, rate, vol, opt, dividend_yield))
    delta = (p_sp - p_sm) / (2.0 * ds)
    gamma = (p_sp - 2.0 * p0 + p_sm) / (ds * ds)

    p_vp = float(bsm_price(spot, strike, time_to_expiry, rate, vol + vol_bump, opt, dividend_yield))
    p_vm = float(bsm_price(spot, strike, time_to_expiry, rate, vol - vol_bump, opt, dividend_yield))
    vega = (p_vp - p_vm) / (2.0 * vol_bump)

    # Theta = -dV/dT
    p_tp = float(bsm_price(spot, strike, time_to_expiry + dt, rate, vol, opt, dividend_yield))
    p_tm = float(bsm_price(spot, strike, time_to_expiry - dt, rate, vol, opt, dividend_yield))
    theta = -(p_tp - p_tm) / (2.0 * dt)

    p_rp = float(bsm_price(spot, strike, time_to_expiry, rate + rate_bump, vol, opt, dividend_yield))
    p_rm = float(bsm_price(spot, strike, time_to_expiry, rate - rate_bump, vol, opt, dividend_yield))
    rho = (p_rp - p_rm) / (2.0 * rate_bump)

    return BSMGreeks(price=p0, delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def _no_arb_bounds(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    option_type: OptionType,
    dividend_yield: float,
) -> tuple[float, float]:
    disc_s = spot * math.exp(-dividend_yield * time_to_expiry)
    disc_k = strike * math.exp(-rate * time_to_expiry)
    if option_type == "call":
        return max(0.0, disc_s - disc_k), disc_s
    return max(0.0, disc_k - disc_s), disc_k


def _initial_vol_guess(
    price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    option_type: OptionType,
    dividend_yield: float,
) -> float:
    """Corrado-Miller / Brenner-Subrahmanyam heuristic clamped to [0.01, 2.0]."""
    disc_s = spot * math.exp(-dividend_yield * time_to_expiry)
    disc_k = strike * math.exp(-rate * time_to_expiry)
    if option_type == "call":
        c_mid = price - 0.5 * (disc_s - disc_k)
    else:
        c_mid = price + 0.5 * (disc_s - disc_k)
    radicand = c_mid * c_mid - ((disc_s - disc_k) ** 2) / math.pi
    denom = 0.5 * (disc_s + disc_k) * math.sqrt(time_to_expiry)
    if radicand > 0.0 and denom > 0.0:
        guess = math.sqrt(2.0 * math.pi) * (c_mid + math.sqrt(radicand)) / denom
        if math.isfinite(guess):
            return min(max(guess, 1e-2), 2.0)
    return 0.25


def implied_volatility_newton(
    price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    initial_guess: float | None = None,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float:
    """Solve BSM implied volatility with pure Newton-Raphson updates."""
    opt = _validate_option_type(option_type)
    if time_to_expiry <= 0.0:
        raise ValueError("time_to_expiry must be strictly positive for implied volatility")
    lower, upper = _no_arb_bounds(spot, strike, time_to_expiry, rate, opt, dividend_yield)
    eps_bound = 1e-12 * max(1.0, spot, strike)
    if price < lower - eps_bound or price > upper + eps_bound:
        raise ValueError(f"price {price:.6g} outside no-arbitrage bounds [{lower:.6g}, {upper:.6g}]")
    if price <= lower + eps_bound:
        return 0.0

    sigma = (
        _initial_vol_guess(price, spot, strike, time_to_expiry, rate, opt, dividend_yield)
        if initial_guess is None
        else float(initial_guess)
    )
    for _ in range(max_iter):
        g = bsm_greeks(spot, strike, time_to_expiry, rate, sigma, opt, dividend_yield)
        diff = float(g.price) - price
        if abs(diff) <= tol * max(1.0, abs(price)):
            return sigma
        vega = float(g.vega)
        if vega < 1e-14:
            raise RuntimeError("Newton-Raphson stalled: vega too small")
        step = diff / vega
        next_sigma = sigma - step
        if next_sigma <= 1e-12 or not math.isfinite(next_sigma):
            raise RuntimeError("Newton-Raphson left positive volatility domain")
        sigma = next_sigma
        if abs(step) <= tol * max(1.0, sigma):
            return sigma
    raise RuntimeError(f"Newton-Raphson failed to converge within {max_iter} iterations")


def implied_volatility_brent(
    price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    vol_low: float = 1e-8,
    vol_high: float = 5.0,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> float:
    """Solve BSM implied volatility with Brent's root-finding method."""
    opt = _validate_option_type(option_type)
    if time_to_expiry <= 0.0:
        raise ValueError("time_to_expiry must be strictly positive for implied volatility")
    lower, upper = _no_arb_bounds(spot, strike, time_to_expiry, rate, opt, dividend_yield)
    eps_bound = 1e-12 * max(1.0, spot, strike)
    if price < lower - eps_bound or price > upper + eps_bound:
        raise ValueError(f"price {price:.6g} outside no-arbitrage bounds [{lower:.6g}, {upper:.6g}]")
    if price <= lower + eps_bound:
        return 0.0

    def f(sig: float) -> float:
        return float(bsm_price(spot, strike, time_to_expiry, rate, sig, opt, dividend_yield)) - price

    a = float(vol_low)
    b = float(vol_high)
    fa = f(a)
    fb = f(b)
    while fa > 0.0 and a > 1e-12:
        a *= 0.1
        fa = f(a)
    while fb < 0.0 and b < 50.0:
        b *= 2.0
        fb = f(b)
    if abs(fa) <= tol * max(1.0, abs(price)):
        return a
    if abs(fb) <= tol * max(1.0, abs(price)):
        return b
    if fa * fb > 0.0:
        raise ValueError(
            f"failed to bracket implied volatility for price={price:.6g} in [{a:.3e}, {b:.3e}]"
        )

    if abs(fa) < abs(fb):
        a, b = b, a
        fa, fb = fb, fa
    c, fc = a, fa
    d = e = b - a
    mflag = True

    for _ in range(max_iter):
        if abs(fb) <= tol * max(1.0, abs(price)) or abs(b - a) <= tol * max(1.0, abs(b)):
            return b
        if fa != fc and fb != fc:
            # Inverse quadratic interpolation.
            s = (
                a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
            )
        else:
            # Secant step.
            s = b - fb * (b - a) / (fb - fa)

        lo_bound = (3.0 * a + b) / 4.0
        cond1 = not ((min(lo_bound, b) < s) and (s < max(lo_bound, b)))
        cond2 = mflag and abs(s - b) >= 0.5 * abs(b - c)
        cond3 = (not mflag) and abs(s - b) >= 0.5 * abs(c - d)
        cond4 = mflag and abs(b - c) < tol
        cond5 = (not mflag) and abs(c - d) < tol

        if cond1 or cond2 or cond3 or cond4 or cond5:
            s = 0.5 * (a + b)
            mflag = True
        else:
            mflag = False

        fs = f(s)
        d = e
        e = c
        c, fc = b, fb
        if fa * fs < 0.0:
            b, fb = s, fs
        else:
            a, fa = s, fs
        if abs(fa) < abs(fb):
            a, b = b, a
            fa, fb = fb, fa

    raise RuntimeError(f"Brent solver failed to converge within {max_iter} iterations")


def implied_volatility(
    price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    method: Literal["newton_brent", "newton", "brent"] = "newton_brent",
    tol: float = 1e-10,
) -> float:
    """Solve BSM implied volatility using Newton-Raphson, Brent, or safeguarded hybrid."""
    if method == "newton":
        return implied_volatility_newton(
            price, spot, strike, time_to_expiry, rate, option_type, dividend_yield, tol=tol
        )
    if method == "brent":
        return implied_volatility_brent(
            price, spot, strike, time_to_expiry, rate, option_type, dividend_yield, tol=tol
        )
    if method == "newton_brent":
        try:
            return implied_volatility_newton(
                price, spot, strike, time_to_expiry, rate, option_type, dividend_yield, tol=tol, max_iter=30
            )
        except RuntimeError:
            return implied_volatility_brent(
                price, spot, strike, time_to_expiry, rate, option_type, dividend_yield, tol=tol
            )
    raise ValueError(f"unknown method {method!r}")


# ---------------------------------------------------------------------------
# 2. Heston stochastic volatility Monte Carlo simulator & IV smile/skew
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HestonParams:
    """Parameters for the risk-neutral Heston stochastic volatility model."""

    s0: float
    v0: float
    r: float
    kappa: float
    theta: float
    xi: float
    rho: float
    q: float = 0.0

    def __post_init__(self) -> None:
        if self.s0 <= 0.0:
            raise ValueError("s0 must be positive")
        if self.v0 < 0.0 or self.theta < 0.0:
            raise ValueError("v0 and theta must be non-negative")
        if self.kappa <= 0.0:
            raise ValueError("kappa must be positive")
        if self.xi <= 0.0:
            raise ValueError("xi must be positive")
        if not (-1.0 < self.rho < 1.0):
            raise ValueError("rho must lie strictly in (-1, 1)")

    @property
    def feller_ratio(self) -> float:
        """Ratio ``2 * kappa * theta / xi**2``; strictly > 1 satisfies Feller condition."""
        return (2.0 * self.kappa * self.theta) / (self.xi * self.xi)

    @property
    def satisfies_feller(self) -> bool:
        return self.feller_ratio > 1.0


@dataclass(frozen=True)
class HestonSimulationResult:
    """Terminal (and optional multi-maturity / full path) output from Heston MC."""

    maturities: NDArray[np.float64]
    spots_at_maturities: NDArray[np.float64]  # shape (n_maturities, n_paths)
    variances_at_maturities: NDArray[np.float64]  # shape (n_maturities, n_paths)
    scheme: HestonScheme
    antithetic: bool
    n_paths: int
    n_steps: int

    @property
    def terminal_spot(self) -> NDArray[np.float64]:
        return self.spots_at_maturities[-1]

    @property
    def terminal_variance(self) -> NDArray[np.float64]:
        return self.variances_at_maturities[-1]


def _draw_antithetic_normals(
    rng: np.random.Generator, n_paths: int, antithetic: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if antithetic:
        if n_paths % 2 != 0:
            raise ValueError("n_paths must be even when antithetic=True")
        half = n_paths // 2
        z1 = rng.standard_normal(half)
        z2 = rng.standard_normal(half)
        return np.concatenate([z1, -z1]), np.concatenate([z2, -z2])
    return rng.standard_normal(n_paths), rng.standard_normal(n_paths)


def _heston_qe_step(
    log_s: NDArray[np.float64],
    v: NDArray[np.float64],
    params: HestonParams,
    dt: float,
    z_v: NDArray[np.float64],
    z_perp: NDArray[np.float64],
    psi_c: float = 1.5,
    gamma1: float = 0.5,
    gamma2: float = 0.5,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Single Andersen (2008) QE step with discrete-time martingale correction."""
    kappa, theta, xi, rho = params.kappa, params.theta, params.xi, params.rho
    exp_kdt = math.exp(-kappa * dt)
    one_m_exp = 1.0 - exp_kdt

    # Exact conditional moments of v_{t+dt} given v_t.
    m = theta + (v - theta) * exp_kdt
    m = np.maximum(m, 1e-16)
    s2 = (
        v * (xi * xi) * exp_kdt * one_m_exp / kappa
        + theta * (xi * xi) * (one_m_exp * one_m_exp) / (2.0 * kappa)
    )
    psi = s2 / (m * m)

    # Discretization coefficients for log-price update (Andersen 2008, Eq. 33).
    k0_raw = -(rho * kappa * theta / xi) * dt
    k1 = gamma1 * dt * (kappa * rho / xi - 0.5) - rho / xi
    k2 = gamma2 * dt * (kappa * rho / xi - 0.5) + rho / xi
    k3 = gamma1 * dt * (1.0 - rho * rho)
    k4 = gamma2 * dt * (1.0 - rho * rho)
    a_coef = k2 + 0.5 * k4
    c_prev = k1 + 0.5 * k3

    v_next = np.empty_like(v)
    k0 = np.full_like(v, k0_raw)

    quad = psi <= psi_c
    if np.any(quad):
        inv_psi = 2.0 / psi[quad]
        b2 = inv_psi - 1.0 + np.sqrt(inv_psi) * np.sqrt(np.maximum(inv_psi - 1.0, 0.0))
        b = np.sqrt(np.maximum(b2, 0.0))
        a_q = m[quad] / (1.0 + b2)
        v_next[quad] = a_q * (b + z_v[quad]) ** 2

        # Exact martingale correction when 2 * a_q * a_coef < 1.
        denom = 1.0 - 2.0 * a_q * a_coef
        valid = denom > 1e-12
        k0_q = np.full_like(a_q, k0_raw)
        if np.any(valid):
            d_val = denom[valid]
            k0_q[valid] = (
                -(a_q[valid] * b2[valid] * a_coef) / d_val
                + 0.5 * np.log(d_val)
                - c_prev * v[quad][valid]
            )
        k0[quad] = k0_q

    exp_mask = ~quad
    if np.any(exp_mask):
        psi_e = psi[exp_mask]
        m_e = m[exp_mask]
        p = (psi_e - 1.0) / (psi_e + 1.0)
        beta = (1.0 - p) / m_e
        u = _norm_cdf_array_fast(z_v[exp_mask])
        # Clip away from 1.0 so log argument stays strictly positive.
        u = np.minimum(u, 1.0 - 1e-15)
        v_e = np.zeros_like(psi_e)
        pos = u > p
        if np.any(pos):
            v_e[pos] = np.log((1.0 - p[pos]) / (1.0 - u[pos])) / beta[pos]
        v_next[exp_mask] = v_e

        # Exact martingale correction when a_coef < beta.
        valid = a_coef < beta - 1e-12
        k0_e = np.full_like(psi_e, k0_raw)
        if np.any(valid):
            b_val = beta[valid]
            p_val = p[valid]
            mgf = p_val + (b_val * (1.0 - p_val)) / (b_val - a_coef)
            k0_e[valid] = -np.log(np.maximum(mgf, 1e-300)) - c_prev * v[exp_mask][valid]
        k0[exp_mask] = k0_e

    vol_term = np.sqrt(np.maximum(k3 * v + k4 * v_next, 0.0))
    log_s_next = log_s + (params.r - params.q) * dt + k0 + k1 * v + k2 * v_next + vol_term * z_perp
    return log_s_next, v_next


def simulate_heston(
    params: HestonParams,
    maturity: float | Sequence[float],
    n_paths: int = 40_000,
    n_steps: int = 100,
    scheme: HestonScheme = "qe",
    antithetic: bool = True,
    seed: int = 42,
) -> HestonSimulationResult:
    """Simulate Heston spot/variance paths up to one or more maturities.

    When multiple maturities are passed, each maturity is snapped cleanly into the
    time grid so all target slices come from a single coherent Monte Carlo run.
    """
    if scheme not in ("full_truncation", "qe"):
        raise ValueError(f"scheme must be 'full_truncation' or 'qe', got {scheme!r}")
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be positive")
    if np.ndim(maturity) == 0:
        mat_arr = np.array([float(maturity)], dtype=np.float64)
    else:
        mat_arr = np.sort(np.asarray(maturity, dtype=np.float64))
    if mat_arr.size == 0 or np.any(mat_arr <= 0.0):
        raise ValueError("maturities must be non-empty and strictly positive")

    t_max = float(mat_arr[-1])
    base_grid = np.linspace(0.0, t_max, n_steps + 1)
    # Merge exact requested maturities into the time grid.
    grid = np.unique(np.concatenate([base_grid, mat_arr]))
    mat_indices = {int(np.searchsorted(grid, m)): idx for idx, m in enumerate(mat_arr)}

    rng = np.random.default_rng(seed)
    log_s = np.full(n_paths, math.log(params.s0), dtype=np.float64)
    v = np.full(n_paths, params.v0, dtype=np.float64)

    spots_out = np.empty((mat_arr.size, n_paths), dtype=np.float64)
    vars_out = np.empty((mat_arr.size, n_paths), dtype=np.float64)
    rho = params.rho
    rho_perp = math.sqrt(1.0 - rho * rho)
    drift = params.r - params.q

    for step in range(1, grid.size):
        dt = float(grid[step] - grid[step - 1])
        z_v, z_perp = _draw_antithetic_normals(rng, n_paths, antithetic)

        if scheme == "full_truncation":
            sqrt_dt = math.sqrt(dt)
            v_pos = np.maximum(v, 0.0)
            sqrt_v_dt = np.sqrt(v_pos) * sqrt_dt
            z_s = rho * z_v + rho_perp * z_perp
            log_s = log_s + (drift - 0.5 * v_pos) * dt + sqrt_v_dt * z_s
            v = v + params.kappa * (params.theta - v_pos) * dt + params.xi * sqrt_v_dt * z_v
        else:
            log_s, v = _heston_qe_step(log_s, v, params, dt, z_v, z_perp)

        if step in mat_indices:
            idx = mat_indices[step]
            spots_out[idx] = np.exp(log_s)
            vars_out[idx] = np.maximum(v, 0.0)

    return HestonSimulationResult(
        maturities=mat_arr,
        spots_at_maturities=spots_out,
        variances_at_maturities=vars_out,
        scheme=scheme,
        antithetic=antithetic,
        n_paths=n_paths,
        n_steps=int(grid.size - 1),
    )


def heston_martingale_check(
    params: HestonParams, sim: HestonSimulationResult, maturity_idx: int = -1
) -> dict[str, float]:
    """Compare MC ``E[S_T]`` against theoretical ``S_0 * exp((r - q) * T)``."""
    t = float(sim.maturities[maturity_idx])
    spots = sim.spots_at_maturities[maturity_idx]
    expected = params.s0 * math.exp((params.r - params.q) * t)
    sample_mean = float(np.mean(spots))
    std_err = float(np.std(spots, ddof=1) / math.sqrt(spots.size))
    abs_err = abs(sample_mean - expected)
    rel_err = abs_err / expected
    z_score = abs_err / std_err if std_err > 0.0 else 0.0
    return {
        "maturity": t,
        "theoretical_mean": expected,
        "mc_mean": sample_mean,
        "mc_std_err": std_err,
        "abs_error": abs_err,
        "rel_error": rel_err,
        "z_score": z_score,
    }


@dataclass(frozen=True)
class ImpliedVolSurface:
    """Implied volatility smile/skew surface extracted from Heston MC prices."""

    maturities: NDArray[np.float64]
    strikes: NDArray[np.float64]
    forward_moneyness: NDArray[np.float64]  # shape (n_maturities, n_strikes): K / F_T
    option_prices: NDArray[np.float64]  # OTM option prices (put for K<F, call for K>=F)
    option_types: list[list[OptionType]]
    implied_vols: NDArray[np.float64]  # shape (n_maturities, n_strikes)
    std_errors: NDArray[np.float64]  # MC price standard errors


def heston_iv_surface(
    params: HestonParams,
    strikes: Sequence[float],
    maturities: Sequence[float],
    n_paths: int = 40_000,
    n_steps: int = 100,
    scheme: HestonScheme = "qe",
    antithetic: bool = True,
    seed: int = 42,
) -> ImpliedVolSurface:
    """Generate an implied volatility smile/skew surface from Heston Monte Carlo.

    Uses out-of-the-money options (puts for ``K < F_T``, calls for ``K >= F_T``) for
    maximum numerical precision when inverting Black-Scholes implied volatility.
    """
    sim = simulate_heston(
        params,
        maturity=maturities,
        n_paths=n_paths,
        n_steps=n_steps,
        scheme=scheme,
        antithetic=antithetic,
        seed=seed,
    )
    k_arr = np.asarray(strikes, dtype=np.float64)
    t_arr = sim.maturities
    n_t, n_k = t_arr.size, k_arr.size

    moneyness = np.empty((n_t, n_k), dtype=np.float64)
    prices = np.empty((n_t, n_k), dtype=np.float64)
    std_errs = np.empty((n_t, n_k), dtype=np.float64)
    ivs = np.empty((n_t, n_k), dtype=np.float64)
    opt_types: list[list[OptionType]] = []

    for i, t in enumerate(t_arr):
        st = sim.spots_at_maturities[i]
        disc = math.exp(-params.r * float(t))
        fwd = params.s0 * math.exp((params.r - params.q) * float(t))
        row_types: list[OptionType] = []
        for j, k in enumerate(k_arr):
            moneyness[i, j] = k / fwd
            if k < fwd:
                opt: OptionType = "put"
                payoff = np.maximum(k - st, 0.0) * disc
            else:
                opt = "call"
                payoff = np.maximum(st - k, 0.0) * disc
            row_types.append(opt)
            price_mc = float(np.mean(payoff))
            se_mc = float(np.std(payoff, ddof=1) / math.sqrt(payoff.size))
            prices[i, j] = price_mc
            std_errs[i, j] = se_mc
            try:
                ivs[i, j] = implied_volatility(
                    price_mc, params.s0, float(k), float(t), params.r, opt, params.q
                )
            except (ValueError, RuntimeError):
                ivs[i, j] = float("nan")
        opt_types.append(row_types)

    return ImpliedVolSurface(
        maturities=t_arr,
        strikes=k_arr,
        forward_moneyness=moneyness,
        option_prices=prices,
        option_types=opt_types,
        implied_vols=ivs,
        std_errors=std_errs,
    )


# ---------------------------------------------------------------------------
# 3. GARCH(1,1) simulation, exact Gaussian QMLE & OOS volatility forecasting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GARCHParams:
    """Parameters for a stationary GARCH(1,1) process."""

    omega: float
    alpha: float
    beta: float
    mu: float = 0.0

    def __post_init__(self) -> None:
        if self.omega <= 0.0:
            raise ValueError("omega must be strictly positive")
        if self.alpha < 0.0 or self.beta < 0.0:
            raise ValueError("alpha and beta must be non-negative")
        if self.alpha + self.beta >= 1.0:
            raise ValueError("alpha + beta must be strictly < 1 for covariance stationarity")

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def unconditional_variance(self) -> float:
        return self.omega / (1.0 - self.alpha - self.beta)

    @property
    def unconditional_vol(self) -> float:
        return math.sqrt(self.unconditional_variance)


@dataclass(frozen=True)
class GARCHSimulationResult:
    """Simulated GARCH(1,1) return series and latent conditional variance."""

    returns: NDArray[np.float64]
    variances: NDArray[np.float64]
    innovations: NDArray[np.float64]


def simulate_garch11(
    params: GARCHParams,
    n_obs: int,
    burn_in: int = 200,
    seed: int = 42,
) -> GARCHSimulationResult:
    """Simulate a stationary GARCH(1,1) series with Gaussian innovations."""
    if n_obs <= 0 or burn_in < 0:
        raise ValueError("n_obs must be positive and burn_in non-negative")
    rng = np.random.default_rng(seed)
    total = n_obs + burn_in
    z = rng.standard_normal(total)
    eps = np.empty(total, dtype=np.float64)
    sigma2 = np.empty(total, dtype=np.float64)

    omega, alpha, beta = params.omega, params.alpha, params.beta
    h_prev = params.unconditional_variance
    e_prev = math.sqrt(h_prev) * float(z[0])
    sigma2[0] = h_prev
    eps[0] = e_prev

    for t in range(1, total):
        h = omega + alpha * (e_prev * e_prev) + beta * h_prev
        e = math.sqrt(h) * float(z[t])
        sigma2[t] = h
        eps[t] = e
        h_prev = h
        e_prev = e

    sl = slice(burn_in, total)
    return GARCHSimulationResult(
        returns=params.mu + eps[sl],
        variances=sigma2[sl],
        innovations=z[sl],
    )


def garch11_filter(
    eps: ArrayLike,
    omega: float,
    alpha: float,
    beta: float,
    init_var: float | None = None,
) -> NDArray[np.float64]:
    """Run the exact GARCH(1,1) conditional variance recursion ``sigma2[t]``."""
    e = np.asarray(eps, dtype=np.float64)
    n = e.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    e2 = e * e
    h = float(np.mean(e2)) if init_var is None else float(init_var)
    h = max(h, 1e-12)
    sigma2 = np.empty(n, dtype=np.float64)
    sigma2[0] = h
    for t in range(1, n):
        h = omega + alpha * float(e2[t - 1]) + beta * h
        sigma2[t] = h
    return sigma2


def garch11_nll_and_grad(
    eps: ArrayLike,
    omega: float,
    alpha: float,
    beta: float,
    init_var: float | None = None,
) -> tuple[float, NDArray[np.float64]]:
    """Exact Gaussian negative log-likelihood and analytical gradient wrt (omega, alpha, beta)."""
    e = np.asarray(eps, dtype=np.float64)
    n = e.size
    if n == 0:
        raise ValueError("eps must be non-empty")
    e2 = e * e
    h = float(np.mean(e2)) if init_var is None else float(init_var)
    h = max(h, 1e-12)

    dh_dw = 0.0
    dh_da = 0.0
    dh_db = 0.0

    nll = 0.0
    g_w = 0.0
    g_a = 0.0
    g_b = 0.0

    for t in range(n):
        if t > 0:
            e2_prev = float(e2[t - 1])
            h_prev = h
            h = omega + alpha * e2_prev + beta * h_prev
            if h < 1e-14:
                h = 1e-14
            dh_dw = 1.0 + beta * dh_dw
            dh_da = e2_prev + beta * dh_da
            dh_db = h_prev + beta * dh_db

        inv_h = 1.0 / h
        ratio = float(e2[t]) * inv_h
        nll += 0.5 * (_LOG_2PI + math.log(h) + ratio)
        # d(NLL_t) / dh_t = 0.5 * (1 - e_t^2 / h_t) / h_t
        dl_dh = 0.5 * (1.0 - ratio) * inv_h
        g_w += dl_dh * dh_dw
        g_a += dl_dh * dh_da
        g_b += dl_dh * dh_db

    return nll, np.array([g_w, g_a, g_b], dtype=np.float64)


def _unpack_garch_theta(u: NDArray[np.float64], var_scale: float) -> tuple[float, float, float]:
    """Map unconstrained R^3 vector to strictly stationary (omega, alpha, beta)."""
    # Keep persistence capped strictly below 1 for numerical stability.
    max_pers = 0.9999
    # Clip logits to prevent overflow in exp.
    u0 = float(np.clip(u[0], -20.0, 20.0))
    u1 = float(np.clip(u[1], -20.0, 20.0))
    u2 = float(np.clip(u[2], -20.0, 20.0))
    omega = var_scale * math.exp(u0)
    m = max(0.0, u1, u2)
    e0 = math.exp(-m)
    e1 = math.exp(u1 - m)
    e2 = math.exp(u2 - m)
    denom = e0 + e1 + e2
    alpha = max_pers * (e1 / denom)
    beta = max_pers * (e2 / denom)
    return omega, alpha, beta


def _pack_garch_theta(omega: float, alpha: float, beta: float, var_scale: float) -> NDArray[np.float64]:
    max_pers = 0.9999
    a = min(max(alpha, 1e-6), max_pers - 2e-6)
    b = min(max(beta, 1e-6), max_pers - a - 1e-6)
    slack = max(max_pers - a - b, 1e-6)
    return np.array(
        [math.log(max(omega / var_scale, 1e-12)), math.log(a / slack), math.log(b / slack)],
        dtype=np.float64,
    )


def _nll_grad_unconstrained(
    u: NDArray[np.float64], eps: NDArray[np.float64], init_var: float, var_scale: float
) -> tuple[float, NDArray[np.float64]]:
    max_pers = 0.9999
    omega, alpha, beta = _unpack_garch_theta(u, var_scale)
    nll, g = garch11_nll_and_grad(eps, omega, alpha, beta, init_var=init_var)
    # Chain rule through omega = var_scale * exp(u0) and scaled softmax (alpha, beta).
    pa = alpha / max_pers
    pb = beta / max_pers
    gu0 = g[0] * omega
    gu1 = alpha * (g[1] * (1.0 - pa) - g[2] * pb)
    gu2 = beta * (g[2] * (1.0 - pb) - g[1] * pa)
    return nll, np.array([gu0, gu1, gu2], dtype=np.float64)


def _bfgs_minimize(
    obj_grad,
    x0: NDArray[np.float64],
    tol: float = 1e-6,
    max_iter: int = 120,
) -> tuple[NDArray[np.float64], float, NDArray[np.float64], int, bool]:
    """Compact BFGS minimizer with Armijo backtracking line search."""
    x = x0.copy()
    n = x.size
    h_inv = np.eye(n, dtype=np.float64)
    f, g = obj_grad(x)
    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        if float(np.linalg.norm(g)) <= tol:
            converged = True
            break
        p = -(h_inv @ g)
        slope = float(g @ p)
        if slope >= 0.0 or not math.isfinite(slope):
            h_inv = np.eye(n, dtype=np.float64)
            p = -g
            slope = float(g @ p)

        # Backtracking Armijo line search.
        step = 1.0
        c1 = 1e-4
        accepted = False
        x_new = x
        f_new = f
        g_new = g
        for _ in range(30):
            cand = x + step * p
            if np.all(np.isfinite(cand)):
                fc, gc = obj_grad(cand)
                if math.isfinite(fc) and np.all(np.isfinite(gc)) and fc <= f + c1 * step * slope:
                    x_new, f_new, g_new = cand, fc, gc
                    accepted = True
                    break
            step *= 0.5

        if not accepted:
            converged = float(np.linalg.norm(g)) <= 1e-3
            break

        s = x_new - x
        y = g_new - g
        sy = float(s @ y)
        if sy > 1e-12:
            rho = 1.0 / sy
            i_mat = np.eye(n, dtype=np.float64)
            v_mat = i_mat - rho * np.outer(s, y)
            h_inv = v_mat @ h_inv @ v_mat.T + rho * np.outer(s, s)
        x, f, g = x_new, f_new, g_new
        if float(np.linalg.norm(s)) <= 1e-10 and abs(slope) <= tol:
            converged = True
            break

    if not converged and float(np.linalg.norm(g)) <= tol:
        converged = True
    return x, f, g, it, converged


@dataclass(frozen=True)
class GARCHFitResult:
    """Result of exact recursive Gaussian QMLE estimation for GARCH(1,1)."""

    params: GARCHParams
    log_likelihood: float
    n_obs: int
    n_iter: int
    converged: bool
    grad_norm: float
    init_var: float


def fit_garch11_qmle(
    returns: ArrayLike,
    demean: bool = True,
    init_var: float | None = None,
    max_iter: int = 120,
    tol: float = 1e-6,
) -> GARCHFitResult:
    """Estimate GARCH(1,1) parameters by exact recursive Gaussian QMLE."""
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1 or r.size < 20:
        raise ValueError("returns must be a 1D array with at least 20 observations")
    mu = float(np.mean(r)) if demean else 0.0
    eps = r - mu
    sample_var = float(np.mean(eps * eps))
    if sample_var <= 0.0:
        raise ValueError("returns have zero variance")
    h0 = sample_var if init_var is None else float(init_var)

    # Multi-start over diverse (alpha, beta) regimes; scale by sample variance.
    seeds = [
        (0.05, 0.90),
        (0.10, 0.80),
        (0.15, 0.70),
        (0.03, 0.70),
        (0.20, 0.50),
    ]

    def obj_grad(u: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        return _nll_grad_unconstrained(u, eps, init_var=h0, var_scale=sample_var)

    best_nll = math.inf
    best_u = np.zeros(3, dtype=np.float64)
    best_g = np.zeros(3, dtype=np.float64)
    best_it = 0
    best_conv = False

    for a0, b0 in seeds:
        w0 = max(sample_var * (1.0 - a0 - b0), 1e-10)
        u0 = _pack_garch_theta(w0, a0, b0, sample_var)
        u_opt, nll_opt, g_opt, it, conv = _bfgs_minimize(obj_grad, u0, tol=tol, max_iter=max_iter)
        if nll_opt < best_nll:
            best_nll = nll_opt
            best_u = u_opt
            best_g = g_opt
            best_it = it
            best_conv = conv

    omega, alpha, beta = _unpack_garch_theta(best_u, sample_var)
    return GARCHFitResult(
        params=GARCHParams(omega=omega, alpha=alpha, beta=beta, mu=mu),
        log_likelihood=-best_nll,
        n_obs=int(r.size),
        n_iter=best_it,
        converged=best_conv,
        grad_norm=float(np.linalg.norm(best_g)),
        init_var=h0,
    )


def qlike_loss(forecast_var: ArrayLike, realized_var: ArrayLike) -> float:
    """Patton (2011) QLIKE loss: ``mean(log(h) + y / h)`` (handles y == 0 safely)."""
    h = np.asarray(forecast_var, dtype=np.float64)
    y = np.asarray(realized_var, dtype=np.float64)
    if np.any(h <= 0.0):
        raise ValueError("forecast_var must be strictly positive")
    return float(np.mean(np.log(h) + y / h))


def mse_loss(forecast_var: ArrayLike, realized_var: ArrayLike) -> float:
    """Mean squared error between predicted and realized variance."""
    h = np.asarray(forecast_var, dtype=np.float64)
    y = np.asarray(realized_var, dtype=np.float64)
    return float(np.mean((h - y) ** 2))


@dataclass(frozen=True)
class VolatilityForecastComparison:
    """Out-of-sample 1-step-ahead variance forecasts and loss metrics."""

    garch_fit: GARCHFitResult
    garch_forecasts: NDArray[np.float64]
    const_forecasts: NDArray[np.float64]
    ewma_forecasts: NDArray[np.float64]
    realized_proxy: NDArray[np.float64]  # squared demeaned test returns
    qlike_proxy: dict[str, float]
    mse_proxy: dict[str, float]
    qlike_oracle: dict[str, float] | None
    mse_oracle: dict[str, float] | None


def compare_oos_volatility_forecasts(
    train_returns: ArrayLike,
    test_returns: ArrayLike,
    ewma_lambda: float = 0.94,
    demean: bool = True,
    true_test_variances: ArrayLike | None = None,
) -> VolatilityForecastComparison:
    """Fit GARCH(1,1) on train_returns and evaluate 1-step OOS variance forecasts.

    No look-ahead: GARCH parameters, sample mean, and constant variance are estimated
    strictly on ``train_returns``; only past realized returns update recursion state.
    """
    if not (0.0 < ewma_lambda < 1.0):
        raise ValueError("ewma_lambda must lie strictly in (0, 1)")
    train = np.asarray(train_returns, dtype=np.float64)
    test = np.asarray(test_returns, dtype=np.float64)
    if test.size == 0:
        raise ValueError("test_returns must be non-empty")

    fit = fit_garch11_qmle(train, demean=demean)
    mu = fit.params.mu
    eps_train = train - mu
    eps_test = test - mu
    const_var = float(np.mean(eps_train * eps_train))

    # Propagate GARCH(1,1) strictly forward from final in-sample state.
    in_sample_h = garch11_filter(
        eps_train, fit.params.omega, fit.params.alpha, fit.params.beta, init_var=fit.init_var
    )
    h_prev = float(in_sample_h[-1])
    e_prev = float(eps_train[-1])
    garch_fc = np.empty(test.size, dtype=np.float64)
    for t in range(test.size):
        h_next = fit.params.omega + fit.params.alpha * (e_prev * e_prev) + fit.params.beta * h_prev
        garch_fc[t] = h_next
        h_prev = h_next
        e_prev = float(eps_test[t])

    # EWMA (RiskMetrics lambda=0.94) initialized with in-sample variance.
    ewma_h = const_var
    for t in range(1, train.size):
        ewma_h = ewma_lambda * ewma_h + (1.0 - ewma_lambda) * float(eps_train[t - 1] ** 2)
    e_prev = float(eps_train[-1])
    ewma_fc = np.empty(test.size, dtype=np.float64)
    for t in range(test.size):
        ewma_h = ewma_lambda * ewma_h + (1.0 - ewma_lambda) * (e_prev * e_prev)
        ewma_fc[t] = ewma_h
        e_prev = float(eps_test[t])

    const_fc = np.full(test.size, const_var, dtype=np.float64)
    proxy = eps_test * eps_test

    forecasts = {"garch11": garch_fc, "ewma": ewma_fc, "const": const_fc}
    qlike_proxy = {name: qlike_loss(fc, proxy) for name, fc in forecasts.items()}
    mse_proxy = {name: mse_loss(fc, proxy) for name, fc in forecasts.items()}

    qlike_oracle = None
    mse_oracle = None
    if true_test_variances is not None:
        oracle = np.asarray(true_test_variances, dtype=np.float64)
        qlike_oracle = {name: qlike_loss(fc, oracle) for name, fc in forecasts.items()}
        mse_oracle = {name: mse_loss(fc, oracle) for name, fc in forecasts.items()}

    return VolatilityForecastComparison(
        garch_fit=fit,
        garch_forecasts=garch_fc,
        const_forecasts=const_fc,
        ewma_forecasts=ewma_fc,
        realized_proxy=proxy,
        qlike_proxy=qlike_proxy,
        mse_proxy=mse_proxy,
        qlike_oracle=qlike_oracle,
        mse_oracle=mse_oracle,
    )


# ---------------------------------------------------------------------------
# Benchmark report (uses '### ' headings only)
# ---------------------------------------------------------------------------


def run_benchmark() -> str:
    """Run reproducible CPU benchmarks and return a Markdown summary using '### ' headings."""
    lines: list[str] = [
        "### Stochastic Volatility Benchmark",
        "",
        "> Disclaimer: synthetic simulation for research only, not financial or trading advice.",
        "",
    ]

    # 1. BSM pricing, Greeks parity, and IV solver
    t0 = time.perf_counter()
    s, k, t_exp, r, q, sigma = 100.0, 105.0, 0.75, 0.04, 0.015, 0.22
    call_g = bsm_greeks(s, k, t_exp, r, sigma, "call", q)
    call_fd = bsm_greeks_fd(s, k, t_exp, r, sigma, "call", q)
    pcp = put_call_parity_residual(s, k, t_exp, r, sigma, q)
    iv_nr = implied_volatility_newton(float(call_g.price), s, k, t_exp, r, "call", q)
    iv_br = implied_volatility_brent(float(call_g.price), s, k, t_exp, r, "call", q)
    bsm_ms = (time.perf_counter() - t0) * 1e3

    max_greek_rel = max(
        abs(float(call_g.delta) - float(call_fd.delta)) / abs(float(call_g.delta)),
        abs(float(call_g.gamma) - float(call_fd.gamma)) / abs(float(call_g.gamma)),
        abs(float(call_g.vega) - float(call_fd.vega)) / abs(float(call_g.vega)),
        abs(float(call_g.theta) - float(call_fd.theta)) / abs(float(call_g.theta)),
        abs(float(call_g.rho) - float(call_fd.rho)) / abs(float(call_g.rho)),
    )
    lines.extend(
        [
            "### Black-Scholes-Merton Exactness & IV Recovery",
            f"- Reference call price (S=100, K=105, T=0.75, r=0.04, q=0.015, vol=0.22): {float(call_g.price):.6f}",
            f"- Put-call parity residual: {abs(float(pcp)):.3e}",
            f"- Max analytical vs central-FD Greek relative error: {max_greek_rel:.3e}",
            f"- IV recovery error (Newton-Raphson): {abs(iv_nr - sigma):.3e}",
            f"- IV recovery error (Brent): {abs(iv_br - sigma):.3e}",
            f"- Wall time: {bsm_ms:.2f} ms",
            "",
        ]
    )

    # 2. Heston MC martingale check & IV smile/skew surface
    h_params = HestonParams(s0=100.0, v0=0.04, r=0.03, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)
    n_paths = 20_000
    n_steps = 80
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    maturities = [0.25, 1.0]

    t1 = time.perf_counter()
    sim_ft = simulate_heston(
        h_params, maturity=1.0, n_paths=n_paths, n_steps=n_steps, scheme="full_truncation", antithetic=True, seed=123
    )
    ft_ms = (time.perf_counter() - t1) * 1e3
    mc_ft = heston_martingale_check(h_params, sim_ft)

    t2 = time.perf_counter()
    surf_qe = heston_iv_surface(
        h_params,
        strikes=strikes,
        maturities=maturities,
        n_paths=n_paths,
        n_steps=n_steps,
        scheme="qe",
        antithetic=True,
        seed=123,
    )
    qe_ms = (time.perf_counter() - t2) * 1e3
    sim_qe_1y = simulate_heston(
        h_params, maturity=1.0, n_paths=n_paths, n_steps=n_steps, scheme="qe", antithetic=True, seed=123
    )
    mc_qe = heston_martingale_check(h_params, sim_qe_1y)

    lines.extend(
        [
            "### Heston Stochastic Volatility MC (Antithetic Variates)",
            f"- Params: S0=100, v0=0.04, r=0.03, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7 (Feller ratio={h_params.feller_ratio:.2f})",
            f"- Full-Truncation Euler (T=1.0, {n_paths} paths, {n_steps} steps): E[S_T]={mc_ft['mc_mean']:.4f} vs exp={mc_ft['theoretical_mean']:.4f} (rel_err={mc_ft['rel_error']:.3e}, z={mc_ft['z_score']:.2f}, {ft_ms:.1f} ms)",
            f"- Andersen QE (T=1.0, {n_paths} paths, {n_steps} steps): E[S_T]={mc_qe['mc_mean']:.4f} vs exp={mc_qe['theoretical_mean']:.4f} (rel_err={mc_qe['rel_error']:.3e}, z={mc_qe['z_score']:.2f}, {qe_ms:.1f} ms)",
            "- QE Implied Vol Smile/Skew (%):",
            "",
            "| T (yr) | K=80 | K=90 | K=100 | K=110 | K=120 | Skew (K80-K120) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for i, t_val in enumerate(surf_qe.maturities):
        row = surf_qe.implied_vols[i] * 100.0
        skew = row[0] - row[-1]
        lines.append(
            f"| {t_val:.2f} | {row[0]:.2f} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.2f} | {row[4]:.2f} | {skew:+.2f} |"
        )
    lines.append("")

    # 3. GARCH(1,1) QMLE & OOS volatility forecast comparison
    true_g = GARCHParams(omega=1.5e-6, alpha=0.09, beta=0.88, mu=0.0)
    n_train, n_test = 2000, 1000
    g_sim = simulate_garch11(true_g, n_obs=n_train + n_test, burn_in=250, seed=7)
    t3 = time.perf_counter()
    comp = compare_oos_volatility_forecasts(
        g_sim.returns[:n_train],
        g_sim.returns[n_train:],
        ewma_lambda=0.94,
        demean=True,
        true_test_variances=g_sim.variances[n_train:],
    )
    garch_ms = (time.perf_counter() - t3) * 1e3
    fp = comp.garch_fit.params
    assert comp.qlike_oracle is not None and comp.mse_oracle is not None

    lines.extend(
        [
            "### GARCH(1,1) Exact Gaussian QMLE & OOS Forecast Comparison",
            f"- True params: omega={true_g.omega:.2e}, alpha={true_g.alpha:.4f}, beta={true_g.beta:.4f} (pers={true_g.persistence:.4f})",
            f"- QMLE params: omega={fp.omega:.2e}, alpha={fp.alpha:.4f}, beta={fp.beta:.4f} (pers={fp.persistence:.4f}, converged={comp.garch_fit.converged}, {comp.garch_fit.n_iter} iters, {garch_ms:.1f} ms)",
            f"- Split: {n_train} train / {n_test} OOS test observations (zero look-ahead)",
            "",
            "| Model | QLIKE (r^2 proxy) | MSE (r^2 proxy) | QLIKE (latent sigma^2) | MSE (latent sigma^2) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, key in [("GARCH(1,1) QMLE", "garch11"), ("EWMA (lambda=0.94)", "ewma"), ("Constant variance", "const")]:
        lines.append(
            f"| {label} | {comp.qlike_proxy[key]:.6f} | {comp.mse_proxy[key]:.3e} | {comp.qlike_oracle[key]:.6f} | {comp.mse_oracle[key]:.3e} |"
        )
    return "\n".join(lines)


__all__ = [
    "BSMGreeks",
    "GARCHFitResult",
    "GARCHParams",
    "GARCHSimulationResult",
    "HestonParams",
    "HestonSimulationResult",
    "ImpliedVolSurface",
    "VolatilityForecastComparison",
    "bsm_greeks",
    "bsm_greeks_fd",
    "bsm_price",
    "compare_oos_volatility_forecasts",
    "fit_garch11_qmle",
    "garch11_filter",
    "garch11_nll_and_grad",
    "heston_iv_surface",
    "heston_martingale_check",
    "implied_volatility",
    "implied_volatility_brent",
    "implied_volatility_newton",
    "mse_loss",
    "norm_cdf",
    "norm_pdf",
    "put_call_parity_residual",
    "qlike_loss",
    "run_benchmark",
    "simulate_garch11",
    "simulate_heston",
]
