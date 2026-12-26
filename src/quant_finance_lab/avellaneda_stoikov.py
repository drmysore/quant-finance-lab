"""Avellaneda-Stoikov (2008) optimal market-making simulator and benchmark.

Implements the exact reservation price, optimal spread, and exponential Poisson
fill-intensity model from Avellaneda & Stoikov (2008), "High-frequency trading
in a limit order book", Quantitative Finance 8(3): 217-224, with optional
adverse-selection price impact and jump-diffusion midprice shocks.

DISCLAIMER: **Synthetic simulation for research only, not financial or trading advice.**
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

StrategyName = Literal["avellaneda_stoikov", "symmetric_fixed", "inventory_capped"]

DISCLAIMER = (
    "**Synthetic simulation for research only, not financial or trading advice.**"
)


@dataclass(frozen=True)
class MarketConfig:
    """Parameters for a finite-horizon synthetic limit-order-book simulation."""

    s0: float = 100.0
    sigma: float = 2.0
    horizon: float = 1.0
    n_steps: int = 200
    arrival_rate_a: float = 140.0
    decay_k: float = 1.5
    gamma: float = 0.1
    inventory_cap: int = 5
    fixed_half_spread: float | None = None
    jump_rate: float = 0.0
    jump_std: float = 0.0
    adverse_selection_impact: float = 0.0
    clip_negative_delta: bool = True

    def __post_init__(self) -> None:
        if self.sigma < 0.0:
            raise ValueError("sigma must be non-negative")
        if self.horizon <= 0.0:
            raise ValueError("horizon must be positive")
        if self.n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if self.arrival_rate_a < 0.0:
            raise ValueError("arrival_rate_a must be non-negative")
        if self.decay_k <= 0.0:
            raise ValueError("decay_k must be positive")
        if self.gamma <= 0.0:
            raise ValueError("gamma must be positive")
        if self.inventory_cap <= 0:
            raise ValueError("inventory_cap must be positive")
        if self.fixed_half_spread is not None and self.fixed_half_spread < 0.0:
            raise ValueError("fixed_half_spread must be non-negative")
        if self.jump_rate < 0.0:
            raise ValueError("jump_rate must be non-negative")
        if self.jump_std < 0.0:
            raise ValueError("jump_std must be non-negative")
        if self.adverse_selection_impact < 0.0:
            raise ValueError("adverse_selection_impact must be non-negative")

    @property
    def dt(self) -> float:
        return self.horizon / self.n_steps

    @property
    def default_fixed_half_spread(self) -> float:
        """Time-averaged A-S optimal half-spread over [0, T]."""
        avg_spread = (
            0.5 * self.gamma * (self.sigma**2) * self.horizon
            + (2.0 / self.gamma) * np.log1p(self.gamma / self.decay_k)
        )
        return float(0.5 * avg_spread)


@dataclass(frozen=True)
class EpisodeBatchResult:
    """Raw per-episode outcome arrays for a single strategy simulation."""

    strategy: StrategyName
    terminal_pnl: np.ndarray
    max_abs_inventory: np.ndarray
    terminal_abs_inventory: np.ndarray
    max_drawdown: np.ndarray
    fill_counts: np.ndarray
    mean_quoted_spread: np.ndarray


@dataclass(frozen=True)
class StrategyMetrics:
    """Aggregate summary statistics across simulated Monte Carlo episodes."""

    strategy: StrategyName
    gamma: float
    n_episodes: int
    mean_pnl: float
    std_pnl: float
    sharpe: float
    mean_max_inventory: float
    max_inventory: int
    mean_terminal_abs_inventory: float
    mean_max_drawdown: float
    worst_max_drawdown: float
    mean_fills: float
    mean_spread: float


def reservation_price(
    midprice: np.ndarray | float,
    inventory: np.ndarray | float,
    gamma: float,
    sigma: float,
    time_left: np.ndarray | float,
) -> np.ndarray | float:
    """Exact Avellaneda-Stoikov (2008) indifference / reservation price.

    r(s, q, t) = s - q * gamma * sigma^2 * (T - t)
    """
    return midprice - inventory * gamma * (sigma**2) * time_left


def optimal_spread(
    gamma: float,
    sigma: float,
    time_left: np.ndarray | float,
    decay_k: float,
) -> np.ndarray | float:
    """Exact Avellaneda-Stoikov (2008) total optimal bid-ask spread.

    delta_a + delta_b = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)
    """
    if gamma <= 0.0:
        raise ValueError("gamma must be positive")
    if decay_k <= 0.0:
        raise ValueError("decay_k must be positive")
    return gamma * (sigma**2) * time_left + (2.0 / gamma) * np.log1p(gamma / decay_k)


def optimal_quotes(
    midprice: np.ndarray | float,
    inventory: np.ndarray | float,
    gamma: float,
    sigma: float,
    time_left: np.ndarray | float,
    decay_k: float,
) -> tuple[
    np.ndarray | float,
    np.ndarray | float,
    np.ndarray | float,
    np.ndarray | float,
]:
    """Return (bid_price, ask_price, bid_delta, ask_delta) for A-S quoting.

    bid_delta = s - bid_price and ask_delta = ask_price - s.
    """
    r = reservation_price(midprice, inventory, gamma, sigma, time_left)
    spread = optimal_spread(gamma, sigma, time_left, decay_k)
    half = 0.5 * spread
    bid_price = r - half
    ask_price = r + half
    bid_delta = midprice - bid_price
    ask_delta = ask_price - midprice
    return bid_price, ask_price, bid_delta, ask_delta


def fill_intensity(
    delta: np.ndarray | float,
    arrival_rate_a: float,
    decay_k: float,
) -> np.ndarray | float:
    """Exponential Poisson order arrival intensity lambda(delta) = A * exp(-k * delta)."""
    return arrival_rate_a * np.exp(-decay_k * delta)


def fill_probability(
    delta: np.ndarray | float,
    arrival_rate_a: float,
    decay_k: float,
    dt: float,
    *,
    clip_negative_delta: bool = True,
) -> np.ndarray | float:
    """Probability of at least one Poisson fill over step dt: 1 - exp(-lambda(delta) * dt).

    When ``clip_negative_delta`` is True, distances below 0 are clamped to 0 for
    intensity evaluation so probabilities remain bounded by 1 - exp(-A * dt)
    even when inventory skew pushes a quote through the midprice.
    """
    eff_delta = np.maximum(delta, 0.0) if clip_negative_delta else delta
    lam = fill_intensity(eff_delta, arrival_rate_a, decay_k)
    return -np.expm1(-lam * dt)


def _draw_common_shocks(
    config: MarketConfig,
    n_episodes: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw common random numbers (midprice increments, bid/ask fill uniforms)."""
    dt = config.dt
    d_brownian = config.sigma * np.sqrt(dt) * rng.standard_normal(
        (config.n_steps, n_episodes)
    )
    if config.jump_rate > 0.0 and config.jump_std > 0.0:
        jump_counts = rng.poisson(
            config.jump_rate * dt, size=(config.n_steps, n_episodes)
        )
        # Sum of K i.i.d. N(0, sigma_J^2) jumps has variance K * sigma_J^2.
        jump_normals = rng.standard_normal((config.n_steps, n_episodes))
        d_jumps = config.jump_std * np.sqrt(jump_counts) * jump_normals
        ds = d_brownian + d_jumps
    else:
        ds = d_brownian

    u_bid = rng.random((config.n_steps, n_episodes))
    u_ask = rng.random((config.n_steps, n_episodes))
    return ds, u_bid, u_ask


def _simulate_with_shocks(
    strategy: StrategyName,
    config: MarketConfig,
    ds: np.ndarray,
    u_bid: np.ndarray,
    u_ask: np.ndarray,
) -> EpisodeBatchResult:
    """Run one strategy vectorized across episodes on pre-drawn shocks."""
    n_steps, n_episodes = ds.shape
    dt = config.dt

    s = np.full(n_episodes, config.s0, dtype=np.float64)
    cash = np.zeros(n_episodes, dtype=np.float64)
    inv = np.zeros(n_episodes, dtype=np.int64)
    peak_pnl = np.zeros(n_episodes, dtype=np.float64)
    max_dd = np.zeros(n_episodes, dtype=np.float64)
    max_abs_inv = np.zeros(n_episodes, dtype=np.int64)
    fills = np.zeros(n_episodes, dtype=np.int64)
    spread_sum = np.zeros(n_episodes, dtype=np.float64)
    quote_steps = np.zeros(n_episodes, dtype=np.int64)

    half_fixed = (
        config.default_fixed_half_spread
        if config.fixed_half_spread is None
        else config.fixed_half_spread
    )

    for step in range(n_steps):
        time_left = config.horizon - step * dt

        if strategy == "avellaneda_stoikov":
            bid_p, ask_p, bid_d, ask_d = optimal_quotes(
                s, inv, config.gamma, config.sigma, time_left, config.decay_k
            )
            bid_active = np.ones(n_episodes, dtype=bool)
            ask_active = np.ones(n_episodes, dtype=bool)
        elif strategy == "symmetric_fixed":
            bid_d = np.full(n_episodes, half_fixed, dtype=np.float64)
            ask_d = np.full(n_episodes, half_fixed, dtype=np.float64)
            bid_p = s - half_fixed
            ask_p = s + half_fixed
            bid_active = np.ones(n_episodes, dtype=bool)
            ask_active = np.ones(n_episodes, dtype=bool)
        elif strategy == "inventory_capped":
            bid_d = np.full(n_episodes, half_fixed, dtype=np.float64)
            ask_d = np.full(n_episodes, half_fixed, dtype=np.float64)
            bid_p = s - half_fixed
            ask_p = s + half_fixed
            bid_active = inv < config.inventory_cap
            ask_active = inv > -config.inventory_cap
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        both_active = bid_active & ask_active
        spread_sum += np.where(both_active, ask_p - bid_p, 0.0)
        quote_steps += both_active

        p_bid = fill_probability(
            bid_d,
            config.arrival_rate_a,
            config.decay_k,
            dt,
            clip_negative_delta=config.clip_negative_delta,
        )
        p_ask = fill_probability(
            ask_d,
            config.arrival_rate_a,
            config.decay_k,
            dt,
            clip_negative_delta=config.clip_negative_delta,
        )

        bid_fill = bid_active & (u_bid[step] < p_bid)
        ask_fill = ask_active & (u_ask[step] < p_ask)

        # Update inventory and cash at quoted prices before midprice move.
        bid_fill_f = bid_fill.astype(np.float64)
        ask_fill_f = ask_fill.astype(np.float64)
        inv += bid_fill.astype(np.int64) - ask_fill.astype(np.int64)
        cash += ask_fill_f * ask_p - bid_fill_f * bid_p
        fills += bid_fill.astype(np.int64) + ask_fill.astype(np.int64)

        # Adverse selection moves midprice against the passive fill direction.
        s = s + ds[step] + config.adverse_selection_impact * (ask_fill_f - bid_fill_f)

        pnl = cash + inv.astype(np.float64) * s
        np.maximum(peak_pnl, pnl, out=peak_pnl)
        np.maximum(max_dd, peak_pnl - pnl, out=max_dd)
        np.maximum(max_abs_inv, np.abs(inv), out=max_abs_inv)

    terminal_pnl = cash + inv.astype(np.float64) * s
    mean_quoted_spread = np.divide(
        spread_sum,
        quote_steps,
        out=np.zeros(n_episodes, dtype=np.float64),
        where=quote_steps > 0,
    )
    return EpisodeBatchResult(
        strategy=strategy,
        terminal_pnl=terminal_pnl,
        max_abs_inventory=max_abs_inv,
        terminal_abs_inventory=np.abs(inv),
        max_drawdown=max_dd,
        fill_counts=fills,
        mean_quoted_spread=mean_quoted_spread,
    )


def summarize_batch(batch: EpisodeBatchResult, gamma: float) -> StrategyMetrics:
    """Compute honest summary statistics across simulated episodes."""
    n_episodes = int(batch.terminal_pnl.size)
    mean_pnl = float(np.mean(batch.terminal_pnl))
    std_pnl = float(np.std(batch.terminal_pnl, ddof=1)) if n_episodes > 1 else 0.0
    sharpe = mean_pnl / std_pnl if std_pnl > 0.0 else 0.0
    return StrategyMetrics(
        strategy=batch.strategy,
        gamma=gamma,
        n_episodes=n_episodes,
        mean_pnl=mean_pnl,
        std_pnl=std_pnl,
        sharpe=sharpe,
        mean_max_inventory=float(np.mean(batch.max_abs_inventory)),
        max_inventory=int(np.max(batch.max_abs_inventory)),
        mean_terminal_abs_inventory=float(np.mean(batch.terminal_abs_inventory)),
        mean_max_drawdown=float(np.mean(batch.max_drawdown)),
        worst_max_drawdown=float(np.max(batch.max_drawdown)),
        mean_fills=float(np.mean(batch.fill_counts)),
        mean_spread=float(np.mean(batch.mean_quoted_spread)),
    )


def simulate_strategy(
    strategy: StrategyName,
    config: MarketConfig,
    *,
    n_episodes: int = 1000,
    seed: int = 42,
) -> EpisodeBatchResult:
    """Simulate a single market-making strategy across ``n_episodes`` paths."""
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")
    rng = np.random.default_rng(seed)
    ds, u_bid, u_ask = _draw_common_shocks(config, n_episodes, rng)
    return _simulate_with_shocks(strategy, config, ds, u_bid, u_ask)


def compare_strategies(
    config: MarketConfig,
    *,
    n_episodes: int = 1000,
    seed: int = 42,
) -> list[StrategyMetrics]:
    """Compare A-S, symmetric fixed, and inventory-capped symmetric using CRN."""
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")
    rng = np.random.default_rng(seed)
    ds, u_bid, u_ask = _draw_common_shocks(config, n_episodes, rng)
    strategies: tuple[StrategyName, ...] = (
        "avellaneda_stoikov",
        "symmetric_fixed",
        "inventory_capped",
    )
    return [
        summarize_batch(_simulate_with_shocks(name, config, ds, u_bid, u_ask), config.gamma)
        for name in strategies
    ]


def sweep_gamma(
    gammas: tuple[float, ...] = (0.01, 0.1, 0.5),
    *,
    base_config: MarketConfig | None = None,
    n_episodes: int = 1000,
    seed: int = 42,
) -> list[StrategyMetrics]:
    """Run paired CRN strategy comparisons across a grid of risk-aversion values."""
    cfg = base_config if base_config is not None else MarketConfig()
    results: list[StrategyMetrics] = []
    for idx, gamma in enumerate(gammas):
        run_cfg = MarketConfig(
            s0=cfg.s0,
            sigma=cfg.sigma,
            horizon=cfg.horizon,
            n_steps=cfg.n_steps,
            arrival_rate_a=cfg.arrival_rate_a,
            decay_k=cfg.decay_k,
            gamma=gamma,
            inventory_cap=cfg.inventory_cap,
            fixed_half_spread=cfg.fixed_half_spread,
            jump_rate=cfg.jump_rate,
            jump_std=cfg.jump_std,
            adverse_selection_impact=cfg.adverse_selection_impact,
            clip_negative_delta=cfg.clip_negative_delta,
        )
        results.extend(
            compare_strategies(run_cfg, n_episodes=n_episodes, seed=seed + idx)
        )
    return results


def _format_metrics_table(rows: list[StrategyMetrics]) -> str:
    header = (
        "| gamma | Strategy | Mean PnL | Std PnL | Sharpe | "
        "Mean Max \\|q\\| | Max \\|q\\| | Mean MDD | Worst MDD | Mean Fills | Mean Spread |"
    )
    sep = (
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r.gamma:.2f} | `{r.strategy}` | {r.mean_pnl:.2f} | {r.std_pnl:.2f} | "
            f"{r.sharpe:.2f} | {r.mean_max_inventory:.2f} | {r.max_inventory} | "
            f"{r.mean_max_drawdown:.2f} | {r.worst_max_drawdown:.2f} | "
            f"{r.mean_fills:.1f} | {r.mean_spread:.3f} |"
        )
    return "\n".join(lines)


def run_benchmark(
    *,
    n_episodes: int = 1000,
    seed: int = 42,
    gammas: tuple[float, ...] = (0.01, 0.1, 0.5),
) -> str:
    """Run reproducible A-S Monte Carlo benchmarks and return Markdown report.

    Uses ``### `` headings only.
    """
    baseline_cfg = MarketConfig(
        s0=100.0,
        sigma=2.0,
        horizon=1.0,
        n_steps=200,
        arrival_rate_a=140.0,
        decay_k=1.5,
        inventory_cap=5,
        jump_rate=0.0,
        jump_std=0.0,
        adverse_selection_impact=0.0,
    )
    toxic_cfg = MarketConfig(
        s0=100.0,
        sigma=2.0,
        horizon=1.0,
        n_steps=200,
        arrival_rate_a=140.0,
        decay_k=1.5,
        inventory_cap=5,
        jump_rate=10.0,
        jump_std=1.0,
        adverse_selection_impact=0.25,
    )

    baseline_rows = sweep_gamma(
        gammas, base_config=baseline_cfg, n_episodes=n_episodes, seed=seed
    )
    toxic_rows = sweep_gamma(
        gammas, base_config=toxic_cfg, n_episodes=n_episodes, seed=seed + 100
    )

    sections = [
        "### Avellaneda-Stoikov (2008) Market-Making Benchmark",
        DISCLAIMER,
        (
            f"Simulation setup: `s0={baseline_cfg.s0:.1f}`, `sigma={baseline_cfg.sigma:.1f}`, "
            f"`T={baseline_cfg.horizon:.1f}`, `n_steps={baseline_cfg.n_steps}` "
            f"(`dt={baseline_cfg.dt:.4f}`), `A={baseline_cfg.arrival_rate_a:.1f}`, "
            f"`k={baseline_cfg.decay_k:.2f}`, `inventory_cap={baseline_cfg.inventory_cap}`, "
            f"`n_episodes={n_episodes}`, `seed={seed}` (common random numbers per `gamma`)."
        ),
        "Sharpe is the unannualized per-episode ratio `mean_pnl / std_pnl` over horizon `T = 1.0`.",
        "### Baseline Diffusion (No Jumps, Zero Toxicity)",
        _format_metrics_table(baseline_rows),
        (
            "### Adverse-Selection Toxicity & Jump-Diffusion Shocks "
            f"(`jump_rate={toxic_cfg.jump_rate:.1f}`, `jump_std={toxic_cfg.jump_std:.1f}`, "
            f"`adverse_selection_impact={toxic_cfg.adverse_selection_impact:.2f}`)"
        ),
        _format_metrics_table(toxic_rows),
        "### Interpretation Notes",
        (
            "- Higher `gamma` widens optimal spreads and strengthens inventory skew, "
            "lowering PnL std, max inventory, and drawdowns across both regimes.\n"
            "- Relative to naive symmetric fixed-spread quoting at the same time-averaged spread, "
            "Avellaneda-Stoikov cuts PnL std and drawdowns substantially while trading off mean PnL "
            "for tighter inventory control (most visibly at `gamma=0.50`).\n"
            "- At low `gamma`, `inventory_capped` can match or exceed Avellaneda-Stoikov on Sharpe "
            "while enforcing `|q| <= inventory_cap`; at higher `gamma`, Avellaneda-Stoikov achieves "
            "lower drawdowns and PnL std through smooth inventory skew.\n"
            "- Under permanent adverse-selection impact (`s += alpha * (ask_fill - bid_fill)`) plus "
            "jump-diffusion shocks, realized variance and drawdowns rise sharply for all strategies. "
            "Simultaneous bid/ask fills cancel out net impact (`ask_fill - bid_fill = 0`), and "
            "inventory-reverting strategies partially offset the `-alpha` per-fill loss because "
            "unwinding existing inventory moves the midprice in favor of remaining holdings.\n"
            "- Discrete-time caveat: fill distances below 0 are clamped to 0 when computing Poisson "
            "intensities so step fill probabilities stay bounded by `1 - exp(-A * dt)`; at large "
            "`gamma`, strong skew pushes the unwinding quote toward/through mid, raising A-S fill "
            "counts above the fixed-spread baselines."
        ),
    ]
    return "\n\n".join(sections)


if __name__ == "__main__":
    print(run_benchmark())
