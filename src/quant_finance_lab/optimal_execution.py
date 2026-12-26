"""Almgren-Chriss (2000) optimal execution trajectory and impact simulator.

Implements the exact discrete-time optimal liquidation model from Almgren &
Chriss (2000/2001), "Optimal execution of portfolio transactions", Journal of
Risk 3(2): 5-39, including:

- Exact hyperbolic optimal holding trajectory and trade schedule.
- Overflow-safe closed-form expected implementation shortfall ``E[IS]``,
  variance ``Var[IS]``, and mean-variance efficient frontier sweeps.
- Vectorized multi-episode Monte Carlo verification under linear permanent
  and temporary market impact.
- Nonlinear square-root temporary impact stress tests (both constant and
  U-shaped intraday liquidity) comparing Almgren-Chriss against TWAP, a
  U-shaped VWAP curve, and aggressive front-loaded liquidation.

DISCLAIMER: **Synthetic simulation for research only, not financial or trading advice.**
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

ImpactMode = Literal["linear", "sqrt"]
LiquidityMode = Literal["constant", "u_shape"]

DISCLAIMER = (
    "**Synthetic simulation for research only, not financial or trading advice.**"
)


@dataclass(frozen=True)
class ExecutionConfig:
    """Parameters for a discrete-time optimal liquidation simulation.

    Default parameters match the classic Almgren & Chriss (2000) institutional
    liquidation example (1M shares at $50 over 5 days, refined to ``n_steps=20``
    quarter-day slices).
    """

    initial_shares: float = 1_000_000.0
    initial_price: float = 50.0
    horizon: float = 5.0
    n_steps: int = 20
    sigma: float = 0.95
    gamma: float = 2.5e-7
    eta: float = 2.5e-6
    epsilon: float = 0.0625
    risk_aversion: float = 1e-6
    daily_volume: float = 5_000_000.0
    sqrt_impact_coef: float = 0.6
    u_shape_amplitude: float = 2.0

    def __post_init__(self) -> None:
        if self.initial_shares <= 0.0:
            raise ValueError("initial_shares must be positive")
        if self.initial_price <= 0.0:
            raise ValueError("initial_price must be positive")
        if self.horizon <= 0.0:
            raise ValueError("horizon must be positive")
        if self.n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if self.sigma < 0.0:
            raise ValueError("sigma must be non-negative")
        if self.gamma < 0.0:
            raise ValueError("gamma must be non-negative")
        if self.eta <= 0.0:
            raise ValueError("eta must be positive")
        if self.epsilon < 0.0:
            raise ValueError("epsilon must be non-negative")
        if self.risk_aversion < 0.0:
            raise ValueError("risk_aversion must be non-negative")
        if self.daily_volume <= 0.0:
            raise ValueError("daily_volume must be positive")
        if self.sqrt_impact_coef < 0.0:
            raise ValueError("sqrt_impact_coef must be non-negative")
        if self.u_shape_amplitude < 0.0:
            raise ValueError("u_shape_amplitude must be non-negative")
        if self.eta_tilde <= 0.0:
            raise ValueError(
                "strict convexity requires eta > 0.5 * gamma * tau "
                f"(got eta={self.eta}, 0.5*gamma*tau={0.5 * self.gamma * self.tau})"
            )

    @property
    def tau(self) -> float:
        """Step duration ``T / N``."""
        return self.horizon / self.n_steps

    @property
    def eta_tilde(self) -> float:
        """Effective temporary impact coefficient ``eta - 0.5 * gamma * tau``."""
        return effective_eta(self.gamma, self.eta, self.tau)

    @property
    def initial_notional(self) -> float:
        """Arrival notional ``X * S_0``."""
        return self.initial_shares * self.initial_price

    @property
    def times(self) -> np.ndarray:
        """Discrete grid times ``t_j = j * tau`` for ``j = 0, ..., N``."""
        return np.linspace(0.0, self.horizon, self.n_steps + 1, dtype=np.float64)


@dataclass(frozen=True)
class TrajectoryResult:
    """Deterministic liquidation schedule and its analytical linear-impact stats."""

    name: str
    times: np.ndarray
    holdings: np.ndarray
    trades: np.ndarray
    risk_aversion: float
    kappa: float
    expected_shortfall: float
    variance_shortfall: float
    std_shortfall: float
    objective: float


@dataclass(frozen=True)
class FrontierPoint:
    """Single point on the Almgren-Chriss mean-variance efficient frontier."""

    risk_aversion: float
    kappa: float
    kappa_horizon: float
    expected_shortfall: float
    variance_shortfall: float
    std_shortfall: float
    objective: float
    first_step_fraction: float
    half_life_time: float


@dataclass(frozen=True)
class EpisodeResult:
    """Monte Carlo implementation-shortfall summary for a single strategy."""

    strategy: str
    impact_mode: ImpactMode
    liquidity_mode: LiquidityMode
    shortfalls: np.ndarray
    mean_shortfall: float
    std_shortfall: float
    p95_shortfall: float
    p99_shortfall: float
    cvar95_shortfall: float
    mean_shortfall_bps: float
    std_shortfall_bps: float
    utility: float


@dataclass(frozen=True)
class VerificationRow:
    """Comparison of closed-form Almgren-Chriss moments against Monte Carlo."""

    risk_aversion: float
    kappa_horizon: float
    n_episodes: int
    analytical_mean: float
    mc_mean: float
    mean_rel_err: float
    mean_z_score: float
    analytical_std: float
    mc_std: float
    std_rel_err: float


def effective_eta(gamma: float, eta: float, tau: float) -> float:
    """Compute effective temporary impact ``eta_tilde = eta - 0.5 * gamma * tau``."""
    return float(eta - 0.5 * gamma * tau)


def decay_rate_kappa(
    risk_aversion: float,
    sigma: float,
    eta_tilde: float,
    tau: float,
    *,
    discrete: bool = True,
) -> float:
    """Compute the Almgren-Chriss urgency parameter ``kappa``.

    In discrete time, ``2 * (cosh(kappa * tau) - 1) = (lambda * sigma^2 / eta_tilde) * tau^2``,
    solved stably via ``kappa = (2 / tau) * arcsinh(0.5 * kappa_tilde * tau)``.
    In continuous time, ``kappa = kappa_tilde = sqrt(lambda * sigma^2 / eta_tilde)``.
    """
    if risk_aversion < 0.0:
        raise ValueError("risk_aversion must be non-negative")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative")
    if eta_tilde <= 0.0:
        raise ValueError("eta_tilde must be positive")
    if tau <= 0.0:
        raise ValueError("tau must be positive")

    kappa_tilde = math.sqrt((risk_aversion * (sigma**2)) / eta_tilde)
    if not discrete:
        return kappa_tilde
    return float((2.0 / tau) * math.asinh(0.5 * kappa_tilde * tau))


def _sinh_ratio_array(u: np.ndarray, x: float) -> np.ndarray:
    """Evaluate ``sinh(u * x) / sinh(x)`` stably for ``u in [0, 1]``, ``x >= 0``."""
    if x < 1e-4:
        x2 = x * x
        num = 1.0 + (u * u) * x2 / 6.0 + ((u**4) * (x2 * x2)) / 120.0
        den = 1.0 + x2 / 6.0 + (x2 * x2) / 120.0
        return u * (num / den)

    # Factor out exp(x) so large kappa*T never overflows float64.
    prefactor = np.exp((u - 1.0) * x)
    num = -np.expm1(-2.0 * u * x)
    den = -math.expm1(-2.0 * x)
    return prefactor * (num / den)


def _sinh_over_arg(a: float) -> float:
    """Evaluate ``sinh(a) / a`` stably near zero."""
    if abs(a) < 1e-2:
        a2 = a * a
        return 1.0 + a2 / 6.0 + (a2 * a2) / 120.0
    return math.sinh(a) / a


def _tanh_over_arg(a: float) -> float:
    """Evaluate ``tanh(a) / a`` stably near zero."""
    if abs(a) < 1e-2:
        a2 = a * a
        return 1.0 - a2 / 3.0 + 2.0 * (a2 * a2) / 15.0
    return math.tanh(a) / a


def almgren_chriss_holdings(
    initial_shares: float,
    horizon: float,
    n_steps: int,
    kappa: float,
) -> np.ndarray:
    """Exact optimal holdings ``x_j = X * sinh(kappa * (T - t_j)) / sinh(kappa * T)``."""
    if initial_shares <= 0.0:
        raise ValueError("initial_shares must be positive")
    if horizon <= 0.0:
        raise ValueError("horizon must be positive")
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    if kappa < 0.0:
        raise ValueError("kappa must be non-negative")

    j = np.arange(n_steps + 1, dtype=np.float64)
    u = (n_steps - j) / n_steps
    holdings = initial_shares * _sinh_ratio_array(u, kappa * horizon)
    holdings[0] = initial_shares
    holdings[-1] = 0.0
    return holdings


def almgren_chriss_trades(holdings: np.ndarray) -> np.ndarray:
    """Convert holdings trajectory ``x_0..x_N`` into trade list ``n_k = x_{k-1} - x_k``."""
    holdings_arr = np.asarray(holdings, dtype=np.float64)
    if holdings_arr.ndim != 1 or holdings_arr.size < 2:
        raise ValueError("holdings must be a 1D array with at least 2 elements")
    return holdings_arr[:-1] - holdings_arr[1:]


def _holdings_from_trades(initial_shares: float, trades: np.ndarray) -> np.ndarray:
    """Reconstruct holdings ``x_0..x_N`` from trade list ``n_1..n_N``."""
    trades_arr = np.asarray(trades, dtype=np.float64)
    holdings = np.empty(trades_arr.size + 1, dtype=np.float64)
    holdings[0] = initial_shares
    holdings[1:] = initial_shares - np.cumsum(trades_arr)
    holdings[-1] = 0.0
    return holdings


def expected_shortfall_from_trades(trades: np.ndarray, cfg: ExecutionConfig) -> float:
    """Exact linear-impact expected implementation shortfall for any trade list.

    ``E[IS] = 0.5 * gamma * X^2 + epsilon * sum(|n_k|) + (eta_tilde / tau) * sum(n_k^2)``.
    """
    n = np.asarray(trades, dtype=np.float64)
    if n.shape != (cfg.n_steps,):
        raise ValueError(f"trades must have shape ({cfg.n_steps},), got {n.shape}")
    perm = 0.5 * cfg.gamma * (cfg.initial_shares**2)
    spread = cfg.epsilon * float(np.sum(np.abs(n)))
    temp = (cfg.eta_tilde / cfg.tau) * float(np.sum(n * n))
    return float(perm + spread + temp)


def variance_shortfall_from_holdings(holdings: np.ndarray, cfg: ExecutionConfig) -> float:
    """Exact linear-impact implementation shortfall variance for any holdings path.

    ``Var[IS] = sigma^2 * tau * sum_{k=1}^N x_k^2``.
    """
    x = np.asarray(holdings, dtype=np.float64)
    if x.shape != (cfg.n_steps + 1,):
        raise ValueError(f"holdings must have shape ({cfg.n_steps + 1},), got {x.shape}")
    return float((cfg.sigma**2) * cfg.tau * float(np.sum(x[1:] * x[1:])))


def _closed_form_sum_trades_sq(
    initial_shares: float,
    n_steps: int,
    kappa: float,
    tau: float,
    horizon: float,
) -> float:
    """Overflow-safe closed form for ``sum_{k=1}^N n_k^2``."""
    u = kappa * tau
    x = kappa * horizon
    if x < 1e-3:
        a = 0.5 * u
        t1 = (1.0 / (2.0 * n_steps)) * ((_sinh_over_arg(a) / _sinh_over_arg(x)) ** 2)
        t2 = (1.0 / (2.0 * n_steps)) * (_tanh_over_arg(a) / _tanh_over_arg(x))
        return float((initial_shares**2) * (t1 + t2))

    # Exact identity: X^2 * [2*N*sinh^2(u/2)/sinh^2(x) + tanh(u/2)/tanh(x)].
    neg_expm1_u = -math.expm1(-u)
    neg_expm1_2x = -math.expm1(-2.0 * x)
    exp_arg = u - 2.0 * x
    term1 = 2.0 * n_steps * math.exp(exp_arg) * ((neg_expm1_u / neg_expm1_2x) ** 2)
    tanh_half_u = neg_expm1_u / (1.0 + math.exp(-u))
    tanh_x = neg_expm1_2x / (1.0 + math.exp(-2.0 * x))
    term2 = tanh_half_u / tanh_x
    return float((initial_shares**2) * (term1 + term2))


def _closed_form_sum_tau_holdings_sq(
    initial_shares: float,
    n_steps: int,
    kappa: float,
    tau: float,
    horizon: float,
) -> float:
    """Overflow-safe closed form for ``tau * sum_{k=1}^N x_k^2``."""
    if n_steps == 1:
        return 0.0
    x = kappa * horizon
    if x < 0.1:
        holdings = almgren_chriss_holdings(initial_shares, horizon, n_steps, kappa)
        return float(tau * float(np.sum(holdings[1:] * holdings[1:])))

    u = kappa * tau
    neg_expm1_2x = -math.expm1(-2.0 * x)
    neg_expm1_2u = -math.expm1(-2.0 * u)
    term1 = (
        2.0
        * tau
        * math.exp(-2.0 * u)
        * (1.0 + math.exp(-2.0 * (x - u)))
        / (neg_expm1_2x * neg_expm1_2u)
    )
    term2 = 4.0 * horizon * math.exp(-2.0 * x) / (neg_expm1_2x * neg_expm1_2x)
    return float(max(0.0, 0.5 * (initial_shares**2) * (term1 - term2)))


def closed_form_shortfall_stats(
    cfg: ExecutionConfig,
    risk_aversion: float | None = None,
    *,
    discrete: bool = True,
) -> tuple[float, float]:
    """Return closed-form ``(E[IS], Var[IS])`` for the optimal Almgren-Chriss path."""
    lam = cfg.risk_aversion if risk_aversion is None else risk_aversion
    kappa = decay_rate_kappa(lam, cfg.sigma, cfg.eta_tilde, cfg.tau, discrete=discrete)
    sum_n2 = _closed_form_sum_trades_sq(
        cfg.initial_shares, cfg.n_steps, kappa, cfg.tau, cfg.horizon
    )
    sum_tau_x2 = _closed_form_sum_tau_holdings_sq(
        cfg.initial_shares, cfg.n_steps, kappa, cfg.tau, cfg.horizon
    )
    exp_is = (
        0.5 * cfg.gamma * (cfg.initial_shares**2)
        + cfg.epsilon * cfg.initial_shares
        + (cfg.eta_tilde / cfg.tau) * sum_n2
    )
    var_is = (cfg.sigma**2) * sum_tau_x2
    return float(exp_is), float(var_is)


def _trajectory_from_trades(
    name: str,
    trades: np.ndarray,
    cfg: ExecutionConfig,
    risk_aversion: float,
    kappa: float,
    holdings: np.ndarray | None = None,
) -> TrajectoryResult:
    h = _holdings_from_trades(cfg.initial_shares, trades) if holdings is None else holdings
    exp_is = expected_shortfall_from_trades(trades, cfg)
    var_is = variance_shortfall_from_holdings(h, cfg)
    std_is = math.sqrt(max(0.0, var_is))
    return TrajectoryResult(
        name=name,
        times=cfg.times,
        holdings=h,
        trades=np.asarray(trades, dtype=np.float64),
        risk_aversion=risk_aversion,
        kappa=kappa,
        expected_shortfall=exp_is,
        variance_shortfall=var_is,
        std_shortfall=std_is,
        objective=exp_is + risk_aversion * var_is,
    )


def almgren_chriss_trajectory(
    cfg: ExecutionConfig,
    risk_aversion: float | None = None,
    *,
    discrete: bool = True,
    name: str = "almgren_chriss",
) -> TrajectoryResult:
    """Compute exact optimal Almgren-Chriss liquidation trajectory and moments."""
    lam = cfg.risk_aversion if risk_aversion is None else risk_aversion
    kappa = decay_rate_kappa(lam, cfg.sigma, cfg.eta_tilde, cfg.tau, discrete=discrete)
    holdings = almgren_chriss_holdings(cfg.initial_shares, cfg.horizon, cfg.n_steps, kappa)
    trades = almgren_chriss_trades(holdings)
    return _trajectory_from_trades(name, trades, cfg, lam, kappa, holdings=holdings)


def twap_trajectory(cfg: ExecutionConfig, *, risk_aversion: float | None = None) -> TrajectoryResult:
    """Uniform time-weighted average price (TWAP) liquidation schedule."""
    lam = cfg.risk_aversion if risk_aversion is None else risk_aversion
    trades = np.full(cfg.n_steps, cfg.initial_shares / cfg.n_steps, dtype=np.float64)
    return _trajectory_from_trades("twap", trades, cfg, lam, kappa=0.0)


def vwap_u_shape_weights(n_steps: int, amplitude: float = 2.0) -> np.ndarray:
    """Normalized U-shaped intraday volume profile ``w_k proportional to 1 + a*(2u-1)^2``."""
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    if amplitude < 0.0:
        raise ValueError("amplitude must be non-negative")
    u = (np.arange(n_steps, dtype=np.float64) + 0.5) / n_steps
    raw = 1.0 + amplitude * ((2.0 * u - 1.0) ** 2)
    return raw / np.sum(raw)


def vwap_u_shape_trajectory(
    cfg: ExecutionConfig,
    *,
    amplitude: float | None = None,
    risk_aversion: float | None = None,
) -> TrajectoryResult:
    """U-shaped intraday VWAP liquidation schedule."""
    lam = cfg.risk_aversion if risk_aversion is None else risk_aversion
    amp = cfg.u_shape_amplitude if amplitude is None else amplitude
    trades = cfg.initial_shares * vwap_u_shape_weights(cfg.n_steps, amplitude=amp)
    return _trajectory_from_trades("vwap_u_shape", trades, cfg, lam, kappa=float("nan"))


def aggressive_front_loaded_trajectory(
    cfg: ExecutionConfig,
    *,
    front_load_rate: float = 1.2,
    risk_aversion: float | None = None,
) -> TrajectoryResult:
    """Exponentially front-loaded liquidation schedule (aggressive early unwind)."""
    if front_load_rate <= 0.0:
        raise ValueError("front_load_rate must be positive")
    lam = cfg.risk_aversion if risk_aversion is None else risk_aversion
    t_mid = (np.arange(cfg.n_steps, dtype=np.float64) + 0.5) * cfg.tau
    weights = np.exp(-front_load_rate * t_mid)
    weights /= np.sum(weights)
    trades = cfg.initial_shares * weights
    return _trajectory_from_trades(
        "aggressive_front_loaded", trades, cfg, lam, kappa=float(front_load_rate)
    )


def efficient_frontier(
    cfg: ExecutionConfig,
    lambdas: tuple[float, ...] | list[float],
    *,
    discrete: bool = True,
) -> list[FrontierPoint]:
    """Sweep risk aversion ``lambda`` along the closed-form efficient frontier."""
    points: list[FrontierPoint] = []
    for lam in lambdas:
        kappa = decay_rate_kappa(lam, cfg.sigma, cfg.eta_tilde, cfg.tau, discrete=discrete)
        exp_is, var_is = closed_form_shortfall_stats(cfg, lam, discrete=discrete)
        std_is = math.sqrt(max(0.0, var_is))
        holdings = almgren_chriss_holdings(cfg.initial_shares, cfg.horizon, cfg.n_steps, kappa)
        first_frac = float((holdings[0] - holdings[1]) / cfg.initial_shares)
        half_life = cfg.horizon * 0.5 if kappa < 1e-12 else math.log(2.0) / kappa
        points.append(
            FrontierPoint(
                risk_aversion=float(lam),
                kappa=kappa,
                kappa_horizon=kappa * cfg.horizon,
                expected_shortfall=exp_is,
                variance_shortfall=var_is,
                std_shortfall=std_is,
                objective=exp_is + lam * var_is,
                first_step_fraction=first_frac,
                half_life_time=min(half_life, cfg.horizon),
            )
        )
    return points


def _step_temporary_impact(
    trades: np.ndarray,
    cfg: ExecutionConfig,
    *,
    impact_mode: ImpactMode,
    liquidity_mode: LiquidityMode,
    volume_profile: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-step temporary impact ``h_k(n_k / tau)`` in $/share."""
    n = np.asarray(trades, dtype=np.float64)
    sign = np.sign(n)
    rate = np.abs(n) / cfg.tau

    if liquidity_mode == "constant":
        rel_liq = np.ones(cfg.n_steps, dtype=np.float64)
    elif liquidity_mode == "u_shape":
        weights = (
            vwap_u_shape_weights(cfg.n_steps, amplitude=cfg.u_shape_amplitude)
            if volume_profile is None
            else np.asarray(volume_profile, dtype=np.float64)
        )
        if weights.shape != (cfg.n_steps,) or np.any(weights <= 0.0):
            raise ValueError("volume_profile must be positive with shape (n_steps,)")
        weights = weights / np.sum(weights)
        rel_liq = weights * cfg.n_steps
    else:
        raise ValueError(f"Unsupported liquidity_mode: {liquidity_mode}")

    if impact_mode == "linear":
        return cfg.epsilon * sign + (cfg.eta / rel_liq) * sign * rate
    if impact_mode == "sqrt":
        local_volume_rate = cfg.daily_volume * rel_liq
        impact = cfg.sqrt_impact_coef * cfg.sigma * np.sqrt(rate / local_volume_rate)
        return cfg.epsilon * sign + sign * impact
    raise ValueError(f"Unsupported impact_mode: {impact_mode}")


def _simulate_with_noise(
    trades: np.ndarray,
    cfg: ExecutionConfig,
    z: np.ndarray,
    *,
    impact_mode: ImpactMode = "linear",
    liquidity_mode: LiquidityMode = "constant",
    volume_profile: np.ndarray | None = None,
    strategy: str = "custom",
    risk_aversion: float | None = None,
) -> EpisodeResult:
    """Vectorized execution simulator using supplied standard-normal shocks ``z``."""
    n = np.asarray(trades, dtype=np.float64)
    if n.shape != (cfg.n_steps,):
        raise ValueError(f"trades must have shape ({cfg.n_steps},), got {n.shape}")
    if z.ndim != 2 or z.shape[1] != cfg.n_steps:
        raise ValueError(f"z must have shape (n_episodes, {cfg.n_steps}), got {z.shape}")

    tau = cfg.tau
    lam = cfg.risk_aversion if risk_aversion is None else risk_aversion

    # Simulate midprice displacement delta_S_k = S_k - S_0 directly to preserve precision.
    increments = cfg.sigma * math.sqrt(tau) * z - cfg.gamma * n[None, :]
    delta_s_prev = np.zeros_like(increments)
    if cfg.n_steps > 1:
        delta_s_prev[:, 1:] = np.cumsum(increments[:, :-1], axis=1)

    temp_impact = _step_temporary_impact(
        n,
        cfg,
        impact_mode=impact_mode,
        liquidity_mode=liquidity_mode,
        volume_profile=volume_profile,
    )
    exec_disp = delta_s_prev - temp_impact[None, :]
    # IS = X * S_0 - sum_k n_k * (S_0 + exec_disp_k) = -sum_k n_k * exec_disp_k (exact when sum(n)=X).
    residual_shares = cfg.initial_shares - float(np.sum(n))
    shortfalls = residual_shares * cfg.initial_price - exec_disp @ n

    mean_is = float(np.mean(shortfalls))
    std_is = float(np.std(shortfalls, ddof=1)) if shortfalls.size > 1 else 0.0
    p95 = float(np.percentile(shortfalls, 95.0))
    p99 = float(np.percentile(shortfalls, 99.0))
    tail = shortfalls[shortfalls >= p95]
    cvar95 = float(np.mean(tail)) if tail.size > 0 else p95
    notional = cfg.initial_notional
    bps_scale = 1e4 / notional

    return EpisodeResult(
        strategy=strategy,
        impact_mode=impact_mode,
        liquidity_mode=liquidity_mode,
        shortfalls=shortfalls,
        mean_shortfall=mean_is,
        std_shortfall=std_is,
        p95_shortfall=p95,
        p99_shortfall=p99,
        cvar95_shortfall=cvar95,
        mean_shortfall_bps=mean_is * bps_scale,
        std_shortfall_bps=std_is * bps_scale,
        utility=mean_is + lam * (std_is**2),
    )


def simulate_execution(
    trades: np.ndarray,
    cfg: ExecutionConfig,
    *,
    n_episodes: int = 3000,
    seed: int = 42,
    impact_mode: ImpactMode = "linear",
    liquidity_mode: LiquidityMode = "constant",
    volume_profile: np.ndarray | None = None,
    strategy: str = "custom",
    risk_aversion: float | None = None,
) -> EpisodeResult:
    """Run Monte Carlo liquidation episodes for a fixed trade schedule."""
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_episodes, cfg.n_steps))
    return _simulate_with_noise(
        trades,
        cfg,
        z,
        impact_mode=impact_mode,
        liquidity_mode=liquidity_mode,
        volume_profile=volume_profile,
        strategy=strategy,
        risk_aversion=risk_aversion,
    )


def verify_analytical_vs_mc(
    cfg: ExecutionConfig,
    lambdas: tuple[float, ...] | list[float],
    *,
    n_episodes: int = 5000,
    seed: int = 42,
) -> list[VerificationRow]:
    """Compare closed-form ``(E[IS], Std[IS])`` against Monte Carlo using CRN."""
    if n_episodes <= 1:
        raise ValueError("n_episodes must be at least 2")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_episodes, cfg.n_steps))
    rows: list[VerificationRow] = []

    for lam in lambdas:
        traj = almgren_chriss_trajectory(cfg, risk_aversion=lam)
        mc = _simulate_with_noise(
            traj.trades,
            cfg,
            z,
            impact_mode="linear",
            liquidity_mode="constant",
            strategy="almgren_chriss",
            risk_aversion=lam,
        )
        se = mc.std_shortfall / math.sqrt(n_episodes) if mc.std_shortfall > 0.0 else 0.0
        mean_diff = mc.mean_shortfall - traj.expected_shortfall
        z_score = 0.0 if se == 0.0 else mean_diff / se
        mean_rel = (
            abs(mean_diff) / abs(traj.expected_shortfall)
            if traj.expected_shortfall != 0.0
            else 0.0
        )
        std_rel = (
            abs(mc.std_shortfall - traj.std_shortfall) / abs(traj.std_shortfall)
            if traj.std_shortfall != 0.0
            else 0.0
        )
        rows.append(
            VerificationRow(
                risk_aversion=float(lam),
                kappa_horizon=traj.kappa * cfg.horizon,
                n_episodes=n_episodes,
                analytical_mean=traj.expected_shortfall,
                mc_mean=mc.mean_shortfall,
                mean_rel_err=mean_rel,
                mean_z_score=z_score,
                analytical_std=traj.std_shortfall,
                mc_std=mc.std_shortfall,
                std_rel_err=std_rel,
            )
        )
    return rows


def compare_strategies(
    cfg: ExecutionConfig,
    *,
    risk_aversion: float | None = None,
    n_episodes: int = 3000,
    seed: int = 42,
    impact_mode: ImpactMode = "linear",
    liquidity_mode: LiquidityMode = "constant",
    front_load_rate: float = 1.2,
) -> list[EpisodeResult]:
    """Compare Almgren-Chriss, TWAP, U-shaped VWAP, and aggressive front-loading (CRN)."""
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")
    lam = cfg.risk_aversion if risk_aversion is None else risk_aversion
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_episodes, cfg.n_steps))

    trajectories = [
        almgren_chriss_trajectory(cfg, risk_aversion=lam),
        twap_trajectory(cfg, risk_aversion=lam),
        vwap_u_shape_trajectory(cfg, risk_aversion=lam),
        aggressive_front_loaded_trajectory(
            cfg, front_load_rate=front_load_rate, risk_aversion=lam
        ),
    ]
    return [
        _simulate_with_noise(
            traj.trades,
            cfg,
            z,
            impact_mode=impact_mode,
            liquidity_mode=liquidity_mode,
            strategy=traj.name,
            risk_aversion=lam,
        )
        for traj in trajectories
    ]


def _format_verification_table(rows: list[VerificationRow]) -> str:
    lines = [
        "| lambda | kappa*T | E[IS] Exact ($) | E[IS] MC ($) | Mean Rel Err | z-score | Std[IS] Exact ($) | Std[IS] MC ($) | Std Rel Err |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.risk_aversion:.1e} | {r.kappa_horizon:.3f} | "
            f"{r.analytical_mean:,.0f} | {r.mc_mean:,.0f} | "
            f"{100.0 * r.mean_rel_err:.2f}% | {r.mean_z_score:+.2f} | "
            f"{r.analytical_std:,.0f} | {r.mc_std:,.0f} | "
            f"{100.0 * r.std_rel_err:.2f}% |"
        )
    return "\n".join(lines)


def _format_frontier_table(points: list[FrontierPoint], notional: float) -> str:
    bps = 1e4 / notional
    lines = [
        "| lambda | kappa*T | E[IS] ($) | E[IS] (bps) | Std[IS] ($) | Std[IS] (bps) | Step-1 Share | Half-Life (d) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in points:
        lines.append(
            f"| {p.risk_aversion:.1e} | {p.kappa_horizon:.3f} | "
            f"{p.expected_shortfall:,.0f} | {p.expected_shortfall * bps:.2f} | "
            f"{p.std_shortfall:,.0f} | {p.std_shortfall * bps:.2f} | "
            f"{100.0 * p.first_step_fraction:.1f}% | {p.half_life_time:.2f} |"
        )
    return "\n".join(lines)


def _format_strategy_table(results: list[EpisodeResult]) -> str:
    lines = [
        "| Strategy | Mean IS ($) | Mean IS (bps) | Std IS ($) | Std IS (bps) | P95 IS ($) | CVaR95 IS ($) | Utility U ($) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r.strategy}` | {r.mean_shortfall:,.0f} | {r.mean_shortfall_bps:.2f} | "
            f"{r.std_shortfall:,.0f} | {r.std_shortfall_bps:.2f} | "
            f"{r.p95_shortfall:,.0f} | {r.cvar95_shortfall:,.0f} | {r.utility:,.0f} |"
        )
    return "\n".join(lines)


def run_benchmark(
    *,
    n_episodes: int = 5000,
    seed: int = 42,
    lambdas: tuple[float, ...] = (1e-9, 1e-7, 5e-7, 1e-6, 3e-6, 1e-5),
) -> str:
    """Run Almgren-Chriss verification, frontier, and stress-test benchmarks.

    Returns a Markdown report using ``### `` headings only.
    """
    cfg = ExecutionConfig()
    frontier = efficient_frontier(cfg, lambdas)
    verify_rows = verify_analytical_vs_mc(cfg, lambdas, n_episodes=n_episodes, seed=seed)
    linear_cmp = compare_strategies(
        cfg,
        n_episodes=n_episodes,
        seed=seed + 10,
        impact_mode="linear",
        liquidity_mode="constant",
    )
    sqrt_const_cmp = compare_strategies(
        cfg,
        n_episodes=n_episodes,
        seed=seed + 20,
        impact_mode="sqrt",
        liquidity_mode="constant",
    )
    sqrt_ushape_cmp = compare_strategies(
        cfg,
        n_episodes=n_episodes,
        seed=seed + 30,
        impact_mode="sqrt",
        liquidity_mode="u_shape",
    )

    max_std_rel = max(r.std_rel_err for r in verify_rows)
    max_abs_z = max(abs(r.mean_z_score) for r in verify_rows)
    ac_lin = linear_cmp[0]
    twap_lin = linear_cmp[1]
    ac_sqrt_u = sqrt_ushape_cmp[0]
    vwap_sqrt_u = sqrt_ushape_cmp[2]

    sections = [
        "### Almgren-Chriss (2000) Optimal Execution Benchmark",
        DISCLAIMER,
        (
            f"Setup: `X={cfg.initial_shares:,.0f}` shares, `S0=${cfg.initial_price:.2f}` "
            f"(notional `${cfg.initial_notional / 1e6:.1f}M`), `T={cfg.horizon:.1f}` days, "
            f"`n_steps={cfg.n_steps}` (`tau={cfg.tau:.2f}` d), `sigma={cfg.sigma:.2f}`, "
            f"`gamma={cfg.gamma:.1e}`, `eta={cfg.eta:.1e}`, `epsilon=${cfg.epsilon:.4f}`, "
            f"`eta_tilde={cfg.eta_tilde:.5e}`, `lambda={cfg.risk_aversion:.1e}`, "
            f"`daily_volume={cfg.daily_volume:,.0f}`, `sqrt_impact_coef={cfg.sqrt_impact_coef:.2f}`, "
            f"`u_shape_amplitude={cfg.u_shape_amplitude:.1f}`, `n_episodes={n_episodes}`, `seed={seed}`."
        ),
        (
            f"Headline: analytical vs MC max `|z|={max_abs_z:.2f}`, max `Std[IS]` rel err `{100.0 * max_std_rel:.2f}%`; "
            f"linear impact utility `almgren_chriss` `${ac_lin.utility:,.0f}` vs `twap` `${twap_lin.utility:,.0f}`; "
            f"sqrt U-shaped liquidity mean IS `vwap_u_shape` `${vwap_sqrt_u.mean_shortfall:,.0f}` "
            f"vs `almgren_chriss` `${ac_sqrt_u.mean_shortfall:,.0f}`."
        ),
        "### Closed-Form Efficient Frontier (Linear Impact)",
        _format_frontier_table(frontier, cfg.initial_notional),
        f"### Analytical vs Monte Carlo Verification (`n_episodes={n_episodes}`, CRN)",
        _format_verification_table(verify_rows),
        f"### Strategy Comparison: Linear Impact, Constant Liquidity (`lambda={cfg.risk_aversion:.1e}`)",
        _format_strategy_table(linear_cmp),
        f"### Stress Test: Square-Root Temporary Impact, Constant Liquidity (`lambda={cfg.risk_aversion:.1e}`)",
        _format_strategy_table(sqrt_const_cmp),
        f"### Stress Test: Square-Root Temporary Impact, U-Shaped Liquidity (`lambda={cfg.risk_aversion:.1e}`)",
        _format_strategy_table(sqrt_ushape_cmp),
        "### Interpretation Notes",
        (
            "- Under constant-liquidity linear permanent and temporary impact, `almgren_chriss` "
            "achieves the exact global minimum of `U = E[IS] + lambda * Var[IS]`; raising `lambda` "
            "increases `kappa * T`, front-loads execution, raises `E[IS]`, and lowers `Std[IS]`.\n"
            "- Monte Carlo paths simulate midprice displacements `delta_S_k = sigma*sqrt(tau)*xi_k - gamma*n_k` "
            "directly rather than evaluating the closed-form shortcut, confirming both `E[IS]` and `Std[IS]`.\n"
            "- Under nonlinear square-root temporary impact (`h(v) = eps + c * sigma * sqrt(v / V)`), "
            "higher trade rates incur sublinear (`v^{1/2}`) marginal impact, shifting the cost-risk tradeoff "
            "relative to the quadratic linear-impact cost model.\n"
            "- When intraday liquidity follows a U-shaped curve while permanent impact stays constant, "
            "`vwap_u_shape` aligns participation with available liquidity and lowers expected execution impact "
            "against constant-rate `twap` and naive front-loading; Almgren-Chriss still controls tail variance "
            "through shorter exposure time.\n"
            "- Modeling caveats: arithmetic Brownian motion allows negative prices on extreme paths, "
            "trades are continuous without lot-size rounding, and real markets exhibit transient impact decay "
            "and stochastic volatility absent from this synthetic simulation."
        ),
    ]
    return "\n\n".join(sections)


if __name__ == "__main__":
    print(run_benchmark())
