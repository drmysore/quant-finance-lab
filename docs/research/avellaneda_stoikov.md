# Avellaneda-Stoikov (2008) Market-Making Simulator

> **Disclaimer:** **Synthetic simulation for research only, not financial or trading advice.**

## Reference Model

This module implements the finite-horizon optimal quoting equations from Avellaneda & Stoikov (2008), *"High-frequency trading in a limit order book"*, Quantitative Finance 8(3): 217-224, in pure NumPy (CPU, `OMP_NUM_THREADS=1`).

- **Reservation (indifference) price:**
  $$r(s, q, t) = s - q \gamma \sigma^2 (T - t)$$
- **Optimal total bid-ask spread:**
  $$\delta^a + \delta^b = \gamma \sigma^2 (T - t) + \frac{2}{\gamma} \ln\!\left(1 + \frac{\gamma}{k}\right)$$
  implemented with `np.log1p(gamma / k)` for numerical stability as $\gamma \to 0^+$, where the spread converges to $2 / k$.
- **Quotes:**
  $$p^b = r - \frac{\delta^a + \delta^b}{2}, \qquad p^a = r + \frac{\delta^a + \delta^b}{2}$$
  with distances from midprice $\delta^b = s - p^b$ and $\delta^a = p^a - s$.
- **Order-arrival intensity:**
  $$\lambda(\delta) = A \exp(-k \delta)$$
  Over a discrete step $\Delta t = T / M$, the probability of at least one fill on a side is $1 - \exp(-\lambda(\delta_{\text{eff}})\Delta t)$ (computed with `-np.expm1(...)`).

## Compared Strategies

All three strategies share **common random numbers (CRN)** for midprice increments and uniform fill draws within each `(gamma, regime)` slice:

1. **`avellaneda_stoikov`**: Exact reservation price and horizon-dependent optimal spread.
2. **`symmetric_fixed`**: Naive symmetric quoting around midprice `s` using the fixed time-averaged A-S half-spread over `[0, T]`:
   $$\bar{\delta} = \frac{1}{2}\left(\frac{1}{2}\gamma\sigma^2 T + \frac{2}{\gamma}\ln\!\left(1 + \frac{\gamma}{k}\right)\right)$$
3. **`inventory_capped`**: Same symmetric fixed half-spread, suppressing the bid when `q >= inventory_cap` and suppressing the ask when `q <= -inventory_cap`.

## Optional Stress Extensions

- **Jump-diffusion midprice shocks:** Compound Poisson jumps with rate `jump_rate` and Gaussian jump size standard deviation `jump_std`.
- **Adverse-selection toxicity:** Permanent post-fill price impact `s += adverse_selection_impact * (ask_fill - bid_fill)` moving the midprice against passive fill direction (down after a bid fill, up after an ask fill).

## Benchmark Results

Reproduce with:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -m quant_finance_lab.avellaneda_stoikov
```

Simulation setup: `s0=100.0`, `sigma=2.0`, `T=1.0`, `n_steps=200` (`dt=0.0050`), `A=140.0`, `k=1.50`, `inventory_cap=5`, `n_episodes=1000`, `seed=42` (common random numbers per `gamma`). Sharpe is the unannualized per-episode ratio `mean_pnl / std_pnl` over horizon `T = 1.0`.

### Baseline Diffusion (No Jumps, Zero Toxicity)

| gamma | Strategy | Mean PnL | Std PnL | Sharpe | Mean Max \|q\| | Max \|q\| | Mean MDD | Worst MDD | Mean Fills | Mean Spread |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | `avellaneda_stoikov` | 60.02 | 8.81 | 6.81 | 7.37 | 18 | 3.39 | 16.30 | 90.2 | 1.349 |
| 0.01 | `symmetric_fixed` | 60.46 | 12.80 | 4.72 | 10.12 | 29 | 6.08 | 42.70 | 90.0 | 1.349 |
| 0.01 | `inventory_capped` | 56.57 | 8.00 | 7.07 | 4.96 | 5 | 2.82 | 9.59 | 84.2 | 1.349 |
| 0.10 | `avellaneda_stoikov` | 57.23 | 6.29 | 9.10 | 4.05 | 10 | 1.23 | 7.67 | 85.5 | 1.492 |
| 0.10 | `symmetric_fixed` | 60.97 | 12.78 | 4.77 | 9.56 | 30 | 5.59 | 40.70 | 81.8 | 1.491 |
| 0.10 | `inventory_capped` | 56.92 | 8.67 | 6.56 | 4.94 | 5 | 2.88 | 10.11 | 76.6 | 1.491 |
| 0.50 | `avellaneda_stoikov` | 42.05 | 5.35 | 7.86 | 2.64 | 6 | 0.90 | 3.86 | 67.6 | 2.156 |
| 0.50 | `symmetric_fixed` | 55.15 | 11.84 | 4.66 | 7.92 | 26 | 4.99 | 47.81 | 51.8 | 2.151 |
| 0.50 | `inventory_capped` | 51.77 | 9.27 | 5.59 | 4.82 | 5 | 3.22 | 15.93 | 48.5 | 2.151 |

### Adverse-Selection Toxicity & Jump-Diffusion Shocks (`jump_rate=10.0`, `jump_std=1.0`, `adverse_selection_impact=0.25`)

| gamma | Strategy | Mean PnL | Std PnL | Sharpe | Mean Max \|q\| | Max \|q\| | Mean MDD | Worst MDD | Mean Fills | Mean Spread |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | `avellaneda_stoikov` | 48.02 | 15.94 | 3.01 | 7.11 | 21 | 9.17 | 84.16 | 90.2 | 1.349 |
| 0.01 | `symmetric_fixed` | 43.44 | 26.94 | 1.61 | 9.86 | 28 | 17.75 | 148.91 | 89.9 | 1.349 |
| 0.01 | `inventory_capped` | 47.45 | 12.78 | 3.71 | 4.94 | 5 | 6.94 | 30.25 | 84.3 | 1.349 |
| 0.10 | `avellaneda_stoikov` | 47.65 | 7.43 | 6.41 | 4.04 | 10 | 2.87 | 31.79 | 85.6 | 1.492 |
| 0.10 | `symmetric_fixed` | 45.35 | 23.82 | 1.90 | 9.46 | 31 | 15.61 | 122.59 | 81.9 | 1.491 |
| 0.10 | `inventory_capped` | 48.70 | 12.31 | 3.95 | 4.93 | 5 | 6.74 | 31.25 | 76.8 | 1.491 |
| 0.50 | `avellaneda_stoikov` | 34.54 | 5.74 | 6.01 | 2.62 | 6 | 1.51 | 14.98 | 68.3 | 2.156 |
| 0.50 | `symmetric_fixed` | 44.83 | 20.76 | 2.16 | 7.84 | 30 | 12.01 | 214.53 | 52.3 | 2.151 |
| 0.50 | `inventory_capped` | 45.78 | 13.03 | 3.51 | 4.79 | 5 | 6.83 | 47.46 | 49.0 | 2.151 |

## Key Findings & Modeling Caveats

- **Risk-return tradeoff:** Avellaneda-Stoikov does not maximize mean PnL against `symmetric_fixed` in the baseline diffusion regime (e.g., at `gamma=0.50`, Mean PnL is `42.05` vs `55.15`), but it cuts PnL std by more than half (`5.35` vs `11.84`) and Mean MDD from `4.99` to `0.90`.
- **Where inventory caps win:** At `gamma=0.01`, `inventory_capped` achieves higher Sharpe than Avellaneda-Stoikov in both regimes (`7.07` vs `6.81` baseline; `3.71` vs `3.01` toxic) and enforces `|q| <= 5` hard. In the toxic regime at `gamma=0.10` and `0.50`, `inventory_capped` also records higher mean PnL (`48.70` vs `47.65`; `45.78` vs `34.54`), though Avellaneda-Stoikov maintains much higher Sharpe (`6.41` vs `3.95`; `6.01` vs `3.51`) and lower drawdowns.
- **Permanent impact & simultaneous fills:** Because adverse-selection impact updates `s += alpha * (ask_fill - bid_fill)`, simultaneous fills within a step cancel net impact, and unwinding existing inventory moves the midprice in favor of remaining holdings. Consequently, mean PnL drops less than `alpha * mean_fills` for inventory-reverting strategies (`avellaneda_stoikov` and `inventory_capped`).
- **Discrete-time approximations:**
  - Fill distances below `0` are clamped to `0` during intensity evaluation (`clip_negative_delta=True`) so probabilities stay bounded by `1 - exp(-A * dt)`. At high `gamma`, strong inventory skew pushes the unwinding quote toward or across mid, raising A-S fill counts (`67.6`) above the fixed-spread baselines (`51.8`, `48.5`).
  - Terminal inventory is marked at the final midprice `S_T` without liquidation fees or tick-size rounding.
  - Real limit-order books add queue priority, latency, non-exponential fill curves, and regime-dependent liquidity absent from this synthetic simulator.
