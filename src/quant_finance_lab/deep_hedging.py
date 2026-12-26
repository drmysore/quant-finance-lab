"""Deep Hedging (Buehler et al., 2019) under proportional transaction costs.

DISCLAIMER: Synthetic simulation for research only, not financial or trading advice.

Implements CPU-only PyTorch + NumPy Deep Hedging (designed for ``OMP_NUM_THREADS=1``
and ``torch.set_num_threads(1)``) for a short European call option on synthetic
geometric Brownian motion (GBM) and Heston stochastic-volatility paths (reusing
:mod:`quant_finance_lab.stochastic_vol` read-only):

1. Market path simulators (GBM exact log-Euler with antithetic variates and
   Heston Andersen QE reusing ``stochastic_vol.simulate_heston``), strictly
   separating train, validation, and held-out out-of-sample test paths.
2. Self-financing discrete-time hedging PnL engine with proportional transaction
   costs ``c * S_t * |delta_t - delta_{t-1}|`` and risk measures:
   - Rockafellar-Uryasev smooth CVaR (``alpha = 0.95``) objective and exact
     empirical CVaR evaluation.
   - Entropic exponential utility risk measure ``(1/lambda) log E[exp(-lambda * PnL)]``
     computed stably via log-sum-exp.
3. Two pure-neural causal policies (no hardcoded BSM delta inputs):
   - ``no_trade_band``: neural network outputs a state-dependent target delta and
     non-negative band half-width ``(center, half_width)`` and applies
     ``delta_t = clip(delta_{t-1}, center - half_width, center + half_width)``.
     Shares weights across time steps so the forward pass executes in a single
     batched matrix multiply before a lightweight scalar clip recurrence.
   - ``recurrent_mlp``: classic semi-recurrent Buehler et al. MLP feeding the
     previous hedge holding ``delta_{t-1}`` directly into the network at each step.
4. Head-to-head baselines starting from the exact same frictionless initial option
   premium ``p0``: unhedged short call, discrete BSM delta hedge, and Leland
   (1985) volatility-adjusted delta hedge across ``c in {0.0, 0.002, 0.005, 0.01}``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time
from typing import Literal, Sequence

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn
import torch.nn.functional as F

from quant_finance_lab.stochastic_vol import (
    HestonParams,
    bsm_greeks,
    bsm_price,
    simulate_heston,
)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

MarketType = Literal["gbm", "heston"]
RiskMeasureType = Literal["cvar", "entropic"]
PolicyType = Literal["no_trade_band", "recurrent_mlp"]

_DEFAULT_COSTS: tuple[float, ...] = (0.0, 0.002, 0.005, 0.01)


def _configure_single_thread() -> None:
    """Force single-threaded PyTorch CPU execution for deterministic benchmarks."""
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass


# ---------------------------------------------------------------------------
# Configuration & market path simulation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HedgingMarketConfig:
    """Contract and dynamics specification for synthetic hedging experiments."""

    market: MarketType = "gbm"
    s0: float = 100.0
    strike: float = 100.0
    maturity: float = 30.0 / 365.0
    n_steps: int = 30
    rate: float = 0.0
    dividend_yield: float = 0.0
    # GBM parameters
    drift: float = 0.0
    sigma: float = 0.20
    # Heston parameters (defaults match stochastic_vol.py benchmark scale)
    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.50
    rho: float = -0.70

    def __post_init__(self) -> None:
        if self.market not in ("gbm", "heston"):
            raise ValueError(f"market must be 'gbm' or 'heston', got {self.market!r}")
        if self.s0 <= 0.0 or self.strike <= 0.0:
            raise ValueError("s0 and strike must be strictly positive")
        if self.maturity <= 0.0 or self.n_steps <= 0:
            raise ValueError("maturity and n_steps must be strictly positive")
        if self.sigma <= 0.0:
            raise ValueError("sigma must be strictly positive")
        if self.v0 < 0.0 or self.theta <= 0.0 or self.kappa <= 0.0 or self.xi <= 0.0:
            raise ValueError("Heston parameters must satisfy v0 >= 0, theta/kappa/xi > 0")
        if not (-1.0 < self.rho < 1.0):
            raise ValueError("rho must lie strictly in (-1, 1)")

    @property
    def dt(self) -> float:
        return self.maturity / self.n_steps

    @property
    def ref_vol(self) -> float:
        """Reference annualized volatility scale (sigma for GBM, sqrt(theta) for Heston)."""
        return self.sigma if self.market == "gbm" else math.sqrt(self.theta)

    def to_heston_params(self) -> HestonParams:
        return HestonParams(
            s0=self.s0,
            v0=self.v0,
            r=self.rate,
            kappa=self.kappa,
            theta=self.theta,
            xi=self.xi,
            rho=self.rho,
            q=self.dividend_yield,
        )


@dataclass(frozen=True)
class MarketPaths:
    """Simulated spot (and optional instantaneous variance) paths.

    Arrays have shape ``(n_paths, n_steps + 1)`` aligned to ``time_grid``.
    """

    spots: NDArray[np.float64]
    variances: NDArray[np.float64] | None
    time_grid: NDArray[np.float64]
    market: MarketType

    @property
    def n_paths(self) -> int:
        return int(self.spots.shape[0])

    @property
    def n_steps(self) -> int:
        return int(self.spots.shape[1] - 1)


def simulate_market_paths(
    cfg: HedgingMarketConfig,
    n_paths: int,
    seed: int = 42,
    antithetic: bool = True,
) -> MarketPaths:
    """Simulate synthetic GBM or Heston paths on ``[0, maturity]``.

    Heston simulation delegates to :func:`quant_finance_lab.stochastic_vol.simulate_heston`
    using the Andersen (2008) quadratic-exponential (QE) scheme.
    """
    if n_paths <= 0:
        raise ValueError("n_paths must be positive")
    if antithetic and n_paths % 2 != 0:
        raise ValueError("n_paths must be even when antithetic=True")

    time_grid = np.linspace(0.0, cfg.maturity, cfg.n_steps + 1, dtype=np.float64)

    if cfg.market == "gbm":
        rng = np.random.default_rng(seed)
        if antithetic:
            half = n_paths // 2
            z_half = rng.standard_normal((half, cfg.n_steps))
            z = np.concatenate([z_half, -z_half], axis=0)
        else:
            z = rng.standard_normal((n_paths, cfg.n_steps))

        dt = cfg.dt
        log_inc = (cfg.drift - 0.5 * cfg.sigma * cfg.sigma) * dt + cfg.sigma * math.sqrt(dt) * z
        log_paths = np.empty((n_paths, cfg.n_steps + 1), dtype=np.float64)
        log_paths[:, 0] = math.log(cfg.s0)
        np.cumsum(log_inc, axis=1, out=log_paths[:, 1:])
        log_paths[:, 1:] += log_paths[:, :1]
        spots = np.exp(log_paths)
        return MarketPaths(spots=spots, variances=None, time_grid=time_grid, market="gbm")

    # Reuse stochastic_vol.simulate_heston read-only by requesting exact grid steps.
    heston_params = cfg.to_heston_params()
    sim = simulate_heston(
        params=heston_params,
        maturity=time_grid[1:],
        n_paths=n_paths,
        n_steps=cfg.n_steps,
        scheme="qe",
        antithetic=antithetic,
        seed=seed,
    )
    spots = np.empty((n_paths, cfg.n_steps + 1), dtype=np.float64)
    variances = np.empty((n_paths, cfg.n_steps + 1), dtype=np.float64)
    spots[:, 0] = cfg.s0
    variances[:, 0] = cfg.v0
    spots[:, 1:] = sim.spots_at_maturities.T
    variances[:, 1:] = np.maximum(sim.variances_at_maturities.T, 0.0)
    return MarketPaths(spots=spots, variances=variances, time_grid=time_grid, market="heston")


def fair_call_premium(
    cfg: HedgingMarketConfig,
    train_paths: MarketPaths | None = None,
) -> float:
    """Compute the frictionless initial short-call premium ``p0``.

    Uses exact BSM price for GBM and discounted mean payoff on ``train_paths``
    for Heston (never touching held-out test paths).
    """
    if cfg.market == "gbm":
        return float(
            bsm_price(
                spot=cfg.s0,
                strike=cfg.strike,
                time_to_expiry=cfg.maturity,
                rate=cfg.rate,
                vol=cfg.sigma,
                option_type="call",
                dividend_yield=cfg.dividend_yield,
            )
        )
    if train_paths is None:
        raise ValueError("train_paths must be provided to estimate Heston premium without test leakage")
    payoff = np.maximum(train_paths.spots[:, -1] - cfg.strike, 0.0)
    return float(math.exp(-cfg.rate * cfg.maturity) * np.mean(payoff))


# ---------------------------------------------------------------------------
# Risk measures & PnL accounting
# ---------------------------------------------------------------------------


def empirical_cvar(losses: NDArray[np.float64], alpha: float = 0.95) -> float:
    """Exact empirical Rockafellar-Uryasev CVaR at confidence level ``alpha``.

    Uses loss convention (``loss = -pnl``), so larger values indicate worse tail risk.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")
    arr = np.asarray(losses, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("losses must be non-empty")
    var_alpha = float(np.quantile(arr, alpha))
    excess = np.maximum(arr - var_alpha, 0.0)
    return float(var_alpha + np.mean(excess) / (1.0 - alpha))


def empirical_entropic_risk(pnl: NDArray[np.float64], risk_aversion: float = 0.5) -> float:
    """Entropic exponential utility risk measure ``(1/lambda) log E[exp(-lambda * pnl)]``.

    Computed stably with a max-shift (equivalent to log-sum-exp). Larger values
    indicate higher risk. For Gaussian PnL ``N(mu, sigma^2)``, equals
    ``-mu + 0.5 * lambda * sigma^2``.
    """
    if risk_aversion <= 0.0:
        raise ValueError("risk_aversion must be strictly positive")
    arr = np.asarray(pnl, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("pnl must be non-empty")
    scaled_loss = -risk_aversion * arr
    shift = float(np.max(scaled_loss))
    lse = shift + math.log(float(np.mean(np.exp(scaled_loss - shift))))
    return float(lse / risk_aversion)


def _smooth_positive_part(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Convex C^1 smooth approximation to ``max(x, 0)`` (exact outside ``(0, eps)``)."""
    if eps <= 0.0:
        return F.relu(x)
    quad = (x * x) / (2.0 * eps)
    linear = x - 0.5 * eps
    return torch.where(x <= 0.0, torch.zeros_like(x), torch.where(x < eps, quad, linear))


def compute_hedging_pnl_numpy(
    spots: NDArray[np.float64],
    deltas: NDArray[np.float64],
    strike: float,
    premium: float,
    cost_rate: float,
    time_grid: NDArray[np.float64],
    rate: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute terminal PnL, transaction costs, and share turnover for a short call.

    Parameters
    ----------
    spots:
        Shape ``(n_paths, n_steps + 1)``.
    deltas:
        Shape ``(n_paths, n_steps)``, holding chosen at ``t_0, ..., t_{N-1}``.
    cost_rate:
        Proportional one-way cost rate ``c`` charged on ``S_t * |delta_t - delta_{t-1}|``
        with ``delta_{-1} = 0``.

    Returns
    -------
    ``(pnl, total_cost, share_turnover)`` each of shape ``(n_paths,)``.
    """
    if cost_rate < 0.0:
        raise ValueError("cost_rate must be non-negative")
    n_paths, n_steps = deltas.shape
    if spots.shape != (n_paths, n_steps + 1):
        raise ValueError(f"spots shape {spots.shape} incompatible with deltas shape {deltas.shape}")

    t_mat = float(time_grid[-1])
    comp_next = np.exp(rate * (t_mat - time_grid[1:]))
    comp_curr = np.exp(rate * (t_mat - time_grid[:-1]))
    dt = np.diff(time_grid)

    # Trading gain in time-T dollars: delta_k * (S_{k+1} - e^{r dt} S_k) * e^{r(T - t_{k+1})}.
    d_s = spots[:, 1:] - np.exp(rate * dt)[None, :] * spots[:, :-1]
    trading_gain = np.sum(deltas * d_s * comp_next[None, :], axis=1)

    prev_deltas = np.zeros_like(deltas)
    prev_deltas[:, 1:] = deltas[:, :-1]
    abs_trades = np.abs(deltas - prev_deltas)
    share_turnover = np.sum(abs_trades, axis=1)
    total_cost = np.sum(cost_rate * spots[:, :-1] * abs_trades * comp_curr[None, :], axis=1)

    payoff = np.maximum(spots[:, -1] - strike, 0.0)
    pnl = premium * math.exp(rate * t_mat) + trading_gain - total_cost - payoff
    return pnl, total_cost, share_turnover


def compute_hedging_pnl_torch(
    spots: torch.Tensor,
    deltas: torch.Tensor,
    strike: float,
    premium: float,
    cost_rate: float,
    comp_curr: torch.Tensor,
    comp_next: torch.Tensor,
    growth: torch.Tensor,
    maturity_factor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch terminal PnL, transaction costs, and turnover."""
    d_s = spots[:, 1:] - spots[:, :-1] * growth.unsqueeze(0)
    trading_gain = torch.sum(deltas * d_s * comp_next.unsqueeze(0), dim=1)

    zeros = torch.zeros((deltas.shape[0], 1), dtype=deltas.dtype, device=deltas.device)
    prev_deltas = torch.cat([zeros, deltas[:, :-1]], dim=1)
    abs_trades = torch.abs(deltas - prev_deltas)
    share_turnover = torch.sum(abs_trades, dim=1)
    total_cost = torch.sum(cost_rate * spots[:, :-1] * abs_trades * comp_curr.unsqueeze(0), dim=1)

    payoff = F.relu(spots[:, -1] - strike)
    pnl = premium * maturity_factor + trading_gain - total_cost - payoff
    return pnl, total_cost, share_turnover


@dataclass(frozen=True)
class StrategyMetrics:
    """Out-of-sample risk, return, and turnover summary for a hedging policy."""

    market: MarketType
    cost_rate: float
    strategy: str
    mean_pnl: float
    std_pnl: float
    cvar_95: float
    entropic_risk: float
    mean_turnover: float
    mean_cost: float


def summarize_strategy(
    pnl: NDArray[np.float64],
    total_cost: NDArray[np.float64],
    share_turnover: NDArray[np.float64],
    market: MarketType,
    cost_rate: float,
    strategy: str,
    cvar_alpha: float = 0.95,
    risk_aversion: float = 0.5,
) -> StrategyMetrics:
    """Aggregate pathwise PnL, cost, and turnover arrays into risk metrics."""
    return StrategyMetrics(
        market=market,
        cost_rate=cost_rate,
        strategy=strategy,
        mean_pnl=float(np.mean(pnl)),
        std_pnl=float(np.std(pnl, ddof=0)),
        cvar_95=empirical_cvar(-pnl, alpha=cvar_alpha),
        entropic_risk=empirical_entropic_risk(pnl, risk_aversion=risk_aversion),
        mean_turnover=float(np.mean(share_turnover)),
        mean_cost=float(np.mean(total_cost)),
    )


# ---------------------------------------------------------------------------
# Classical baselines: unhedged, BSM delta, Leland (1985) volatility-adjusted
# ---------------------------------------------------------------------------


def leland_adjusted_vol(vol: float | NDArray[np.float64], cost_rate: float, dt: float) -> float | NDArray[np.float64]:
    """Leland (1985) adjusted volatility for discrete hedging with one-way cost ``c``.

    For a short option paying proportional one-way cost ``c`` (round-trip ``2c``)
    at interval ``dt``, matching expected transaction cost to gamma exposure yields:

    ``sigma_L = sigma * sqrt(1 + sqrt(8 / pi) * c / (sigma * sqrt(dt)))``.
    """
    if cost_rate < 0.0:
        raise ValueError("cost_rate must be non-negative")
    if dt <= 0.0:
        raise ValueError("dt must be strictly positive")
    if cost_rate == 0.0:
        return vol
    factor = math.sqrt(8.0 / math.pi) * cost_rate / math.sqrt(dt)
    if np.ndim(vol) == 0:
        v = max(float(vol), 1e-8)
        return float(v * math.sqrt(1.0 + factor / v))
    arr = np.maximum(np.asarray(vol, dtype=np.float64), 1e-8)
    return arr * np.sqrt(1.0 + factor / arr)


def compute_bsm_baseline_deltas(
    cfg: HedgingMarketConfig,
    paths: MarketPaths,
    cost_rate: float = 0.0,
    leland: bool = False,
) -> NDArray[np.float64]:
    """Compute causal discrete BSM delta hedges (optionally Leland-adjusted).

    For GBM paths, uses the true constant volatility ``cfg.sigma``. For Heston
    paths, uses the instantaneous spot volatility ``sqrt(v_t)`` (floored at
    ``1e-4``) so the BSM baseline observes the same volatility state as the
    Deep Hedging policy.
    """
    s = paths.spots[:, :-1]
    tau = (cfg.maturity - paths.time_grid[:-1])[None, :]
    if paths.variances is not None:
        base_vol: float | NDArray[np.float64] = np.maximum(np.sqrt(paths.variances[:, :-1]), 1e-4)
    else:
        base_vol = cfg.sigma
    eff_vol = leland_adjusted_vol(base_vol, cost_rate, cfg.dt) if leland else base_vol
    greeks = bsm_greeks(
        spot=s,
        strike=cfg.strike,
        time_to_expiry=tau,
        rate=cfg.rate,
        vol=eff_vol,
        option_type="call",
        dividend_yield=cfg.dividend_yield,
    )
    return np.asarray(greeks.delta, dtype=np.float64)


# ---------------------------------------------------------------------------
# Feature construction & neural Deep Hedging policies
# ---------------------------------------------------------------------------


def build_state_features(
    cfg: HedgingMarketConfig,
    spots: torch.Tensor,
    variances: torch.Tensor | None,
    time_grid: torch.Tensor,
) -> torch.Tensor:
    """Construct strictly causal, scale-normalized market state features.

    Returns tensor of shape ``(n_paths, n_steps, n_features)`` with NO BSM delta
    input:
    - ``log_moneyness = log(S_t / K) / ref_vol``
    - ``tau_norm = (T - t) / T``
    - ``sqrt_tau_norm = sqrt((T - t) / T)``
    - ``z_moneyness = clamp(log(S_t / K) / (vol_t * sqrt(tau_t + 0.25 * dt)), -4, 4)``
    - (Heston only) ``sqrt(v_t) / ref_vol - 1.0`` and ``sqrt(v_t)``
    """
    s = spots[:, :-1]
    n_paths, n_steps = s.shape
    ref_vol = cfg.ref_vol
    log_m = torch.log(s / cfg.strike)

    tau = (cfg.maturity - time_grid[:-1]).unsqueeze(0).expand(n_paths, n_steps)
    tau_norm = tau / cfg.maturity
    sqrt_tau_norm = torch.sqrt(torch.clamp(tau_norm, min=0.0))

    if variances is not None:
        inst_vol = torch.sqrt(torch.clamp(variances[:, :-1], min=1e-8))
        vol_denom = inst_vol
    else:
        inst_vol = None
        vol_denom = torch.full_like(s, ref_vol)

    z_m = torch.clamp(log_m / (vol_denom * torch.sqrt(tau + 0.25 * cfg.dt)), min=-4.0, max=4.0)
    feats = [log_m / ref_vol, tau_norm, sqrt_tau_norm, z_m]
    if inst_vol is not None:
        feats.append(inst_vol / ref_vol - 1.0)
        feats.append(inst_vol)
    return torch.stack(feats, dim=-1)


class DeepHedgingPolicy(nn.Module):
    """Causal neural hedging policy for Buehler et al. (2019) Deep Hedging.

    Supports two pure-neural architectures (zero hardcoded BSM delta inputs):
    - ``no_trade_band``: predicts state-dependent ``(center, half_width)`` via a
      single batched MLP across all ``(n_paths, n_steps)``, then executes the
      differentiable band-clipping recurrence
      ``delta_t = clip(delta_{t-1}, center_t - half_width_t, center_t + half_width_t)``.
    - ``recurrent_mlp``: classic semi-recurrent MLP mapping
      ``(market_features_t, delta_{t-1}) -> delta_t`` step by step.
    """

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 32,
        n_layers: int = 2,
        policy_type: PolicyType = "no_trade_band",
    ) -> None:
        super().__init__()
        if policy_type not in ("no_trade_band", "recurrent_mlp"):
            raise ValueError(f"unknown policy_type {policy_type!r}")
        if hidden_dim <= 0 or n_layers <= 0:
            raise ValueError("hidden_dim and n_layers must be positive")
        self.policy_type = policy_type
        self.n_features = n_features

        in_dim = n_features if policy_type == "no_trade_band" else n_features + 1
        out_dim = 2 if policy_type == "no_trade_band" else 1

        layers: list[nn.Module] = []
        dim = in_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(dim, hidden_dim))
            layers.append(nn.SiLU())
            dim = hidden_dim
        head = nn.Linear(dim, out_dim)
        # Mild initial scale keeps center near 0.5 and initial band small (~0.02).
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        if policy_type == "no_trade_band":
            with torch.no_grad():
                head.bias[1] = -3.9  # softplus(-3.9) ~= 0.02
        layers.append(head)
        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Compute causal hedge holdings ``deltas`` of shape ``(n_paths, n_steps)``."""
        n_paths, n_steps, _ = features.shape
        dtype, device = features.dtype, features.device

        if self.policy_type == "no_trade_band":
            raw = self.net(features)  # single batched matmul over (B, T, F)
            center = torch.sigmoid(raw[..., 0])
            half_width = F.softplus(raw[..., 1])
            lower = torch.clamp(center - half_width, min=0.0, max=1.0)
            upper = torch.clamp(center + half_width, min=0.0, max=1.0)

            delta = torch.zeros(n_paths, dtype=dtype, device=device)
            out: list[torch.Tensor] = []
            for t in range(n_steps):
                delta = torch.clamp(delta, min=lower[:, t], max=upper[:, t])
                out.append(delta)
            return torch.stack(out, dim=1)

        # Classic semi-recurrent MLP feeding delta_{t-1} at each step.
        delta = torch.zeros(n_paths, dtype=dtype, device=device)
        out = []
        for t in range(n_steps):
            inp = torch.cat([features[:, t, :], delta.unsqueeze(1)], dim=1)
            raw_delta = self.net(inp).squeeze(-1)
            delta = torch.sigmoid(raw_delta)
            out.append(delta)
        return torch.stack(out, dim=1)


# ---------------------------------------------------------------------------
# End-to-end training & evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeepHedgingTrainConfig:
    """Hyperparameters for end-to-end Deep Hedging optimization."""

    risk_measure: RiskMeasureType = "cvar"
    cvar_alpha: float = 0.95
    cvar_smoothing: float = 2e-3  # smooth hinge width in S0-normalized loss units
    risk_aversion: float = 0.5  # entropic utility lambda (in dollar PnL units)
    policy_type: PolicyType = "no_trade_band"
    hidden_dim: int = 24
    n_layers: int = 2
    epochs: int = 35
    batch_size: int = 2048
    lr: float = 2.5e-2
    weight_decay: float = 1e-5
    grad_clip: float = 5.0
    val_every: int = 5
    seed: int = 123


@dataclass
class DeepHedgingTrainResult:
    """Trained Deep Hedging policy plus training diagnostics."""

    policy: DeepHedgingPolicy
    premium: float
    cost_rate: float
    train_cfg: DeepHedgingTrainConfig
    loss_history: list[float]
    val_risk_history: list[float]
    best_epoch: int
    wall_time_sec: float


def _prepare_tensors(
    paths: MarketPaths,
    cfg: HedgingMarketConfig,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert NumPy market paths to float32 PyTorch tensors for CPU training."""
    spots = torch.from_numpy(paths.spots.astype(np.float32))
    variances = (
        torch.from_numpy(paths.variances.astype(np.float32)) if paths.variances is not None else None
    )
    time_grid = torch.from_numpy(paths.time_grid.astype(np.float32))
    features = build_state_features(cfg, spots, variances, time_grid)
    t_mat = float(paths.time_grid[-1])
    comp_curr = torch.from_numpy(np.exp(cfg.rate * (t_mat - paths.time_grid[:-1])).astype(np.float32))
    comp_next = torch.from_numpy(np.exp(cfg.rate * (t_mat - paths.time_grid[1:])).astype(np.float32))
    growth = torch.from_numpy(np.exp(cfg.rate * np.diff(paths.time_grid)).astype(np.float32))
    return spots, variances, time_grid, features, comp_curr, comp_next, growth


def train_deep_hedger(
    cfg: HedgingMarketConfig,
    train_paths: MarketPaths,
    val_paths: MarketPaths,
    cost_rate: float,
    train_cfg: DeepHedgingTrainConfig | None = None,
    premium: float | None = None,
) -> DeepHedgingTrainResult:
    """Train a Deep Hedging neural policy end-to-end on synthetic paths.

    Selects the best checkpoint by exact empirical risk on ``val_paths`` so
    reported test metrics remain strictly out-of-sample.
    """
    _configure_single_thread()
    tcfg = train_cfg if train_cfg is not None else DeepHedgingTrainConfig()
    if tcfg.risk_measure not in ("cvar", "entropic"):
        raise ValueError(f"risk_measure must be 'cvar' or 'entropic', got {tcfg.risk_measure!r}")

    torch.manual_seed(tcfg.seed)
    rng = np.random.default_rng(tcfg.seed)
    p0 = fair_call_premium(cfg, train_paths) if premium is None else float(premium)
    mat_factor = math.exp(cfg.rate * cfg.maturity)

    tr_spots, _, _, tr_feats, comp_curr, comp_next, growth = _prepare_tensors(train_paths, cfg)
    va_spots, _, _, va_feats, _, _, _ = _prepare_tensors(val_paths, cfg)

    policy = DeepHedgingPolicy(
        n_features=tr_feats.shape[-1],
        hidden_dim=tcfg.hidden_dim,
        n_layers=tcfg.n_layers,
        policy_type=tcfg.policy_type,
    )

    params: list[nn.Parameter] = list(policy.parameters())
    # Learnable Rockafellar-Uryasev VaR threshold w (in S0-normalized loss units).
    var_param: nn.Parameter | None = None
    if tcfg.risk_measure == "cvar":
        var_param = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        params.append(var_param)

    optimizer = torch.optim.Adam(params, lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(tcfg.epochs, 1))

    n_train = train_paths.n_paths
    batch_size = min(tcfg.batch_size, n_train)
    scale = float(cfg.s0)
    lam_norm = tcfg.risk_aversion * scale  # so exp(-lam * pnl) == exp(-lam_norm * pnl/s0)

    loss_history: list[float] = []
    val_risk_history: list[float] = []
    best_val = math.inf
    best_epoch = 0
    best_state = {k: v.detach().clone() for k, v in policy.state_dict().items()}

    t0 = time.perf_counter()
    for epoch in range(1, tcfg.epochs + 1):
        policy.train()
        perm = rng.permutation(n_train)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            idx_np = perm[start : start + batch_size]
            if idx_np.size < 16 and n_batches > 0:
                continue
            idx = torch.from_numpy(idx_np)
            b_spots = tr_spots[idx]
            b_feats = tr_feats[idx]

            optimizer.zero_grad(set_to_none=True)
            deltas = policy(b_feats)
            pnl, _, _ = compute_hedging_pnl_torch(
                spots=b_spots,
                deltas=deltas,
                strike=cfg.strike,
                premium=p0,
                cost_rate=cost_rate,
                comp_curr=comp_curr,
                comp_next=comp_next,
                growth=growth,
                maturity_factor=mat_factor,
            )

            if tcfg.risk_measure == "cvar":
                assert var_param is not None
                loss_norm = -pnl / scale
                excess = _smooth_positive_part(loss_norm - var_param, tcfg.cvar_smoothing)
                obj = var_param + excess.mean() / (1.0 - tcfg.cvar_alpha)
            else:
                scaled_loss = -lam_norm * (pnl / scale)
                obj = (torch.logsumexp(scaled_loss, dim=0) - math.log(float(pnl.shape[0]))) / lam_norm

            obj.backward()
            torch.nn.utils.clip_grad_norm_(params, tcfg.grad_clip)
            optimizer.step()

            epoch_loss += float(obj.detach().item()) * scale
            n_batches += 1

        scheduler.step()
        loss_history.append(epoch_loss / max(n_batches, 1))

        # Exact validation risk evaluation (no smoothing bias, no leakage to test).
        if epoch == 1 or epoch == tcfg.epochs or epoch % max(tcfg.val_every, 1) == 0:
            policy.eval()
            with torch.no_grad():
                va_deltas = policy(va_feats)
                va_pnl, _, _ = compute_hedging_pnl_torch(
                    spots=va_spots,
                    deltas=va_deltas,
                    strike=cfg.strike,
                    premium=p0,
                    cost_rate=cost_rate,
                    comp_curr=comp_curr,
                    comp_next=comp_next,
                    growth=growth,
                    maturity_factor=mat_factor,
                )
                va_pnl_np = va_pnl.numpy().astype(np.float64)
                if tcfg.risk_measure == "cvar":
                    val_risk = empirical_cvar(-va_pnl_np, alpha=tcfg.cvar_alpha)
                else:
                    val_risk = empirical_entropic_risk(va_pnl_np, risk_aversion=tcfg.risk_aversion)
            val_risk_history.append(val_risk)

            if val_risk < best_val:
                best_val = val_risk
                best_epoch = epoch
                best_state = {k: v.detach().clone() for k, v in policy.state_dict().items()}

    policy.load_state_dict(best_state)
    policy.eval()
    wall_time = time.perf_counter() - t0
    return DeepHedgingTrainResult(
        policy=policy,
        premium=p0,
        cost_rate=cost_rate,
        train_cfg=tcfg,
        loss_history=loss_history,
        val_risk_history=val_risk_history,
        best_epoch=best_epoch,
        wall_time_sec=wall_time,
    )


def evaluate_policy(
    policy: DeepHedgingPolicy,
    cfg: HedgingMarketConfig,
    paths: MarketPaths,
    premium: float,
    cost_rate: float,
    strategy_name: str,
    cvar_alpha: float = 0.95,
    risk_aversion: float = 0.5,
) -> tuple[StrategyMetrics, NDArray[np.float64]]:
    """Run a trained Deep Hedging policy out-of-sample and return metrics and deltas."""
    _configure_single_thread()
    policy.eval()
    spots_t = torch.from_numpy(paths.spots.astype(np.float32))
    vars_t = torch.from_numpy(paths.variances.astype(np.float32)) if paths.variances is not None else None
    grid_t = torch.from_numpy(paths.time_grid.astype(np.float32))
    with torch.no_grad():
        feats = build_state_features(cfg, spots_t, vars_t, grid_t)
        deltas = policy(feats).numpy().astype(np.float64)
    pnl, total_cost, turnover = compute_hedging_pnl_numpy(
        spots=paths.spots,
        deltas=deltas,
        strike=cfg.strike,
        premium=premium,
        cost_rate=cost_rate,
        time_grid=paths.time_grid,
        rate=cfg.rate,
    )
    metrics = summarize_strategy(
        pnl=pnl,
        total_cost=total_cost,
        share_turnover=turnover,
        market=cfg.market,
        cost_rate=cost_rate,
        strategy=strategy_name,
        cvar_alpha=cvar_alpha,
        risk_aversion=risk_aversion,
    )
    return metrics, deltas


# ---------------------------------------------------------------------------
# Head-to-head experiment runner & benchmark formatter
# ---------------------------------------------------------------------------


def run_market_comparison(
    cfg: HedgingMarketConfig,
    costs: Sequence[float] = _DEFAULT_COSTS,
    n_train: int = 8192,
    n_val: int = 2048,
    n_test: int = 8192,
    epochs: int = 45,
    risk_aversion: float = 0.5,
    cvar_alpha: float = 0.95,
    seed: int = 42,
) -> tuple[list[StrategyMetrics], float, float]:
    """Run strict OOS comparison of Deep Hedging vs BSM/Leland/unhedged for one market.

    Returns ``(metrics_list, premium, total_wall_time_sec)``.
    """
    _configure_single_thread()
    t0 = time.perf_counter()

    # Strictly disjoint seeds for train, validation, and held-out test sets.
    train_paths = simulate_market_paths(cfg, n_paths=n_train, seed=seed, antithetic=True)
    val_paths = simulate_market_paths(cfg, n_paths=n_val, seed=seed + 10_000, antithetic=True)
    test_paths = simulate_market_paths(cfg, n_paths=n_test, seed=seed + 20_000, antithetic=True)
    p0 = fair_call_premium(cfg, train_paths=train_paths)

    results: list[StrategyMetrics] = []
    for c_idx, cost_rate in enumerate(costs):
        # 1. Unhedged short call
        zero_deltas = np.zeros((test_paths.n_paths, test_paths.n_steps), dtype=np.float64)
        pnl_u, cost_u, turn_u = compute_hedging_pnl_numpy(
            test_paths.spots, zero_deltas, cfg.strike, p0, cost_rate, test_paths.time_grid, cfg.rate
        )
        results.append(
            summarize_strategy(pnl_u, cost_u, turn_u, cfg.market, cost_rate, "unhedged", cvar_alpha, risk_aversion)
        )

        # 2. Discrete BSM delta hedge
        bsm_d = compute_bsm_baseline_deltas(cfg, test_paths, cost_rate=cost_rate, leland=False)
        pnl_b, cost_b, turn_b = compute_hedging_pnl_numpy(
            test_paths.spots, bsm_d, cfg.strike, p0, cost_rate, test_paths.time_grid, cfg.rate
        )
        results.append(
            summarize_strategy(pnl_b, cost_b, turn_b, cfg.market, cost_rate, "bsm_delta", cvar_alpha, risk_aversion)
        )

        # 3. Discrete Leland (1985) volatility-adjusted delta hedge
        lel_d = compute_bsm_baseline_deltas(cfg, test_paths, cost_rate=cost_rate, leland=True)
        pnl_l, cost_l, turn_l = compute_hedging_pnl_numpy(
            test_paths.spots, lel_d, cfg.strike, p0, cost_rate, test_paths.time_grid, cfg.rate
        )
        results.append(
            summarize_strategy(pnl_l, cost_l, turn_l, cfg.market, cost_rate, "leland_delta", cvar_alpha, risk_aversion)
        )

        # 4. Deep Hedging trained on Rockafellar-Uryasev smooth CVaR-95
        cvar_cfg = DeepHedgingTrainConfig(
            risk_measure="cvar",
            cvar_alpha=cvar_alpha,
            risk_aversion=risk_aversion,
            epochs=epochs,
            seed=seed + 100 * c_idx + 1,
        )
        cvar_res = train_deep_hedger(cfg, train_paths, val_paths, cost_rate, cvar_cfg, premium=p0)
        m_cvar, _ = evaluate_policy(
            cvar_res.policy, cfg, test_paths, p0, cost_rate, "deep_cvar95", cvar_alpha, risk_aversion
        )
        results.append(m_cvar)

        # 5. Deep Hedging trained on entropic exponential utility risk
        ent_cfg = DeepHedgingTrainConfig(
            risk_measure="entropic",
            cvar_alpha=cvar_alpha,
            risk_aversion=risk_aversion,
            epochs=epochs,
            seed=seed + 100 * c_idx + 2,
        )
        ent_res = train_deep_hedger(cfg, train_paths, val_paths, cost_rate, ent_cfg, premium=p0)
        m_ent, _ = evaluate_policy(
            ent_res.policy, cfg, test_paths, p0, cost_rate, "deep_entropic", cvar_alpha, risk_aversion
        )
        results.append(m_ent)

    return results, p0, time.perf_counter() - t0


def _format_results_table(rows: Sequence[StrategyMetrics]) -> list[str]:
    lines = [
        "| Cost c | Strategy | Mean PnL | Std PnL | CVaR-95 | Entropic Risk | Turnover | Mean Cost |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.cost_rate:.3f} | `{r.strategy}` | {r.mean_pnl:+.4f} | {r.std_pnl:.4f} | "
            f"{r.cvar_95:.4f} | {r.entropic_risk:.4f} | {r.mean_turnover:.3f} | {r.mean_cost:.4f} |"
        )
    return lines


def _headline_summary(rows: Sequence[StrategyMetrics], market_label: str) -> str:
    by_cost: dict[float, dict[str, StrategyMetrics]] = {}
    for r in rows:
        by_cost.setdefault(r.cost_rate, {})[r.strategy] = r
    parts: list[str] = []
    for c in sorted(by_cost):
        d = by_cost[c]
        if "bsm_delta" not in d or "leland_delta" not in d or "deep_cvar95" not in d or "deep_entropic" not in d:
            continue
        dc_bsm = d["deep_cvar95"].cvar_95 - d["bsm_delta"].cvar_95
        dc_lel = d["deep_cvar95"].cvar_95 - d["leland_delta"].cvar_95
        de_bsm = d["deep_entropic"].entropic_risk - d["bsm_delta"].entropic_risk
        turn_ratio = (
            d["deep_cvar95"].mean_turnover / d["bsm_delta"].mean_turnover
            if d["bsm_delta"].mean_turnover > 0.0
            else 1.0
        )
        parts.append(
            f"c={c:.3f}: dCVaR(BSM)={dc_bsm:+.3f}, dCVaR(Lel)={dc_lel:+.3f}, dEnt(BSM)={de_bsm:+.3f}, turn={turn_ratio:.2f}x"
        )
    return f"- {market_label} Deep vs baselines (negative = lower risk): " + " | ".join(parts)


def run_benchmark() -> str:
    """Run reproducible CPU Deep Hedging benchmark and return markdown with ``### `` headings only."""
    _configure_single_thread()
    costs = _DEFAULT_COSTS
    risk_aversion = 0.5
    cvar_alpha = 0.95
    n_train = 4096
    n_val = 1024
    n_test = 8192
    epochs = 35

    gbm_cfg = HedgingMarketConfig(
        market="gbm",
        s0=100.0,
        strike=100.0,
        maturity=30.0 / 365.0,
        n_steps=30,
        rate=0.0,
        drift=0.0,
        sigma=0.20,
    )
    heston_cfg = HedgingMarketConfig(
        market="heston",
        s0=100.0,
        strike=100.0,
        maturity=30.0 / 365.0,
        n_steps=30,
        rate=0.0,
        v0=0.04,
        kappa=2.0,
        theta=0.04,
        xi=0.50,
        rho=-0.70,
    )

    gbm_rows, gbm_p0, gbm_time = run_market_comparison(
        gbm_cfg,
        costs=costs,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        epochs=epochs,
        risk_aversion=risk_aversion,
        cvar_alpha=cvar_alpha,
        seed=42,
    )
    heston_rows, heston_p0, heston_time = run_market_comparison(
        heston_cfg,
        costs=costs,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        epochs=epochs,
        risk_aversion=risk_aversion,
        cvar_alpha=cvar_alpha,
        seed=1042,
    )

    lines: list[str] = [
        "### Deep Hedging (Buehler et al., 2019) Benchmark",
        "",
        "**Disclaimer:** Synthetic simulation for research only, not financial or trading advice.",
        "",
        (
            f"Setup: short ATM European call (`S0=100.0`, `K=100.0`, `T=30/365`, `n_steps=30`, `r=0.0`), "
            f"`n_train={n_train}`, `n_val={n_val}`, `n_test={n_test}` (disjoint seeds, strict OOS), "
            f"`epochs={epochs}`, `batch_size=2048`, `hidden_dim=24`, policy=`no_trade_band` (pure neural, no BSM delta input), "
            f"`CVaR alpha={cvar_alpha:.2f}`, entropic `lambda={risk_aversion:.2f}`."
        ),
        "All strategies start from the identical frictionless initial premium `p0`.",
        "Risk convention: loss = `-PnL`, so lower `CVaR-95` and lower `Entropic Risk` are better.",
        "Turnover is mean total shares traded `E[sum_t |delta_t - delta_{t-1}|]` per 1 short call.",
        "",
        f"### GBM Market (`sigma=0.20`, `p0={gbm_p0:.4f}`, wall time `{gbm_time:.2f} s`)",
        "",
        *_format_results_table(gbm_rows),
        "",
        (
            f"### Heston Stochastic Vol (`v0=theta=0.04`, `kappa=2.0`, `xi=0.50`, `rho=-0.70`, "
            f"`p0={heston_p0:.4f}`, wall time `{heston_time:.2f} s`)"
        ),
        "",
        *_format_results_table(heston_rows),
        "",
        "### Headline Summary",
        "",
        _headline_summary(gbm_rows, "GBM"),
        _headline_summary(heston_rows, "Heston"),
        "- Baselines on Heston observe instantaneous `sqrt(v_t)` for an apples-to-apples vol-state comparison.",
        "- Unhedged short call has zero turnover/cost and maximum tail risk; Leland flattens delta near ATM to curb cost drag at higher `c`.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
