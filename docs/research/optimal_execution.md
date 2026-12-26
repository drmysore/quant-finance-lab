# Almgren-Chriss (2000) Optimal Execution & Impact Stress Tests

> **Disclaimer:** **Synthetic simulation for research only, not financial or trading advice.**

## Reference Model

This module implements the exact discrete-time optimal liquidation framework of Almgren & Chriss (2000/2001), *"Optimal execution of portfolio transactions"*, Journal of Risk 3(2): 5-39, in pure NumPy (CPU, `OMP_NUM_THREADS=1`).

- **Grid & trade list:** Liquidate $X > 0$ shares over horizon $T > 0$ in $N$ equal steps of length $\tau = T / N$ ($t_j = j\tau$), with remaining holdings $x_0 = X$, $x_N = 0$, and interval trades $n_k = x_{k-1} - x_k$.
- **Price & execution dynamics:**
  $$S_k = S_{k-1} + \sigma \sqrt{\tau}\,\xi_k - \gamma n_k, \qquad \tilde{S}_k = S_{k-1} - h(n_k / \tau)$$
  with i.i.d. $\xi_k \sim \mathcal{N}(0, 1)$, linear permanent impact coefficient $\gamma$, and linear temporary impact $h(v) = \varepsilon \operatorname{sgn}(v) + \eta v$.
- **Implementation shortfall moments:**
  $$\mathbb{E}[\mathrm{IS}] = \frac{1}{2}\gamma X^2 + \varepsilon \sum_{k=1}^N |n_k| + \frac{\tilde{\eta}}{\tau} \sum_{k=1}^N n_k^2, \qquad \mathrm{Var}[\mathrm{IS}] = \sigma^2 \tau \sum_{k=1}^N x_k^2$$
  where $\tilde{\eta} = \eta - \frac{1}{2}\gamma\tau > 0$ is required for strict convexity of the mean-variance objective $U(x) = \mathbb{E}[\mathrm{IS}] + \lambda \mathrm{Var}[\mathrm{IS}]$.
- **Exact optimal trajectory:**
  $$x_j = X \frac{\sinh(\kappa(T - t_j))}{\sinh(\kappa T)}, \qquad \kappa = \frac{2}{\tau}\operatorname{arcsinh}\!\left(\frac{\tau}{2}\sqrt{\frac{\lambda \sigma^2}{\tilde{\eta}}}\right)$$
  Factoring out $e^{\kappa T}$ with `np.expm1` avoids float64 overflow at large $\kappa T$, and Taylor series handle $\kappa T \to 0^+$ (recovering TWAP smoothly).
- **Closed-form moments:**
  $$\sum_{k=1}^N n_k^2 = X^2\left[\frac{2N\sinh^2(\kappa\tau/2)}{\sinh^2(\kappa T)} + \frac{\tanh(\kappa\tau/2)}{\tanh(\kappa T)}\right]$$
  $$\mathrm{Var}[\mathrm{IS}] = \frac{1}{2}\sigma^2 X^2\left[\tau\frac{\cosh(\kappa(T-\tau))}{\sinh(\kappa T)\sinh(\kappa\tau)} - \frac{T}{\sinh^2(\kappa T)}\right]$$

## Compared Strategies & Stress Tests

All comparisons use **common random numbers (CRN)** across 5,000 Monte Carlo episodes simulating midprice displacements $\Delta S_k = S_k - S_0$ directly:

1. **`almgren_chriss`**: Exact discrete-time optimal schedule for `risk_aversion=lambda`.
2. **`twap`**: Uniform liquidation ($n_k = X / N$).
3. **`vwap_u_shape`**: Intraday U-shaped volume curve $w_k \propto 1 + a(2u_k - 1)^2$ ($u_k = (k + 0.5)/N$, $a=2.0$).
4. **`aggressive_front_loaded`**: Exponentially front-loaded decay $n_k \propto \exp(-1.2\,t_{k-1/2})$.

Nonlinear stress tests replace linear temporary impact with an empirically motivated square-root law:
$$h_k(v) = \varepsilon \operatorname{sgn}(v) + c\,\sigma\,\operatorname{sgn}(v)\sqrt{\frac{|v|}{V_k}}$$
under both **constant intraday liquidity** ($V_k = V_{\text{daily}}$) and **U-shaped intraday liquidity** ($V_k = V_{\text{daily}} \cdot N w_k$).

## Benchmark Results

Reproduce with:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -m quant_finance_lab.optimal_execution
```

Setup: `X=1,000,000` shares, `S0=$50.00` (notional `$50.0M`), `T=5.0` days, `n_steps=20` (`tau=0.25` d), `sigma=0.95`, `gamma=2.5e-07`, `eta=2.5e-06`, `epsilon=$0.0625`, `eta_tilde=2.46875e-06`, `lambda=1.0e-06`, `daily_volume=5,000,000`, `sqrt_impact_coef=0.60`, `u_shape_amplitude=2.0`, `n_episodes=5000`, `seed=42`.

### Closed-Form Efficient Frontier (Linear Impact)

| lambda | kappa*T | E[IS] ($) | E[IS] (bps) | Std[IS] ($) | Std[IS] (bps) | Step-1 Share | Half-Life (d) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0e-09 | 0.096 | 681,251 | 136.25 | 1,179,580 | 235.92 | 5.0% | 5.00 |
| 1.0e-07 | 0.956 | 688,986 | 137.80 | 1,109,877 | 221.98 | 6.3% | 3.63 |
| 5.0e-07 | 2.137 | 794,055 | 158.81 | 920,754 | 184.15 | 10.4% | 1.62 |
| 1.0e-06 | 3.020 | 956,847 | 191.37 | 788,610 | 157.72 | 14.1% | 1.15 |
| 3.0e-06 | 5.221 | 1,470,114 | 294.02 | 573,448 | 114.69 | 23.0% | 0.66 |
| 1.0e-05 | 9.471 | 2,482,962 | 496.59 | 378,097 | 75.62 | 37.7% | 0.37 |

### Analytical vs Monte Carlo Verification (`n_episodes=5000`, CRN)

| lambda | kappa*T | E[IS] Exact ($) | E[IS] MC ($) | Mean Rel Err | z-score | Std[IS] Exact ($) | Std[IS] MC ($) | Std Rel Err |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0e-09 | 0.096 | 681,251 | 687,451 | 0.91% | +0.37 | 1,179,580 | 1,175,079 | 0.38% |
| 1.0e-07 | 0.956 | 688,986 | 694,553 | 0.81% | +0.36 | 1,109,877 | 1,105,722 | 0.37% |
| 5.0e-07 | 2.137 | 794,055 | 798,018 | 0.50% | +0.31 | 920,754 | 917,800 | 0.32% |
| 1.0e-06 | 3.020 | 956,847 | 959,860 | 0.31% | +0.27 | 788,610 | 786,766 | 0.23% |
| 3.0e-06 | 5.221 | 1,470,114 | 1,472,168 | 0.14% | +0.25 | 573,448 | 573,777 | 0.06% |
| 1.0e-05 | 9.471 | 2,482,962 | 2,484,709 | 0.07% | +0.33 | 378,097 | 379,853 | 0.46% |

### Strategy Comparison: Linear Impact, Constant Liquidity (`lambda=1.0e-06`)

| Strategy | Mean IS ($) | Mean IS (bps) | Std IS ($) | Std IS (bps) | P95 IS ($) | CVaR95 IS ($) | Utility U ($) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `almgren_chriss` | 949,095 | 189.82 | 791,195 | 158.24 | 2,249,345 | 2,601,180 | 1,575,084 |
| `twap` | 671,950 | 134.39 | 1,181,560 | 236.31 | 2,641,581 | 3,150,805 | 2,068,033 |
| `vwap_u_shape` | 738,736 | 147.75 | 1,134,612 | 226.92 | 2,625,405 | 3,112,822 | 2,026,079 |
| `aggressive_front_loaded` | 1,660,745 | 332.15 | 523,855 | 104.77 | 2,517,801 | 2,746,490 | 1,935,169 |

### Stress Test: Square-Root Temporary Impact, Constant Liquidity (`lambda=1.0e-06`)

| Strategy | Mean IS ($) | Mean IS (bps) | Std IS ($) | Std IS (bps) | P95 IS ($) | CVaR95 IS ($) | Utility U ($) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `almgren_chriss` | 333,020 | 66.60 | 765,747 | 153.15 | 1,628,721 | 1,941,931 | 919,388 |
| `twap` | 323,453 | 64.69 | 1,151,482 | 230.30 | 2,242,861 | 2,736,220 | 1,649,365 |
| `vwap_u_shape` | 327,782 | 65.56 | 1,112,110 | 222.42 | 2,186,160 | 2,648,575 | 1,564,571 |
| `aggressive_front_loaded` | 367,116 | 73.42 | 508,813 | 101.76 | 1,211,645 | 1,431,149 | 626,008 |

### Stress Test: Square-Root Temporary Impact, U-Shaped Liquidity (`lambda=1.0e-06`)

| Strategy | Mean IS ($) | Mean IS (bps) | Std IS ($) | Std IS (bps) | P95 IS ($) | CVaR95 IS ($) | Utility U ($) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `almgren_chriss` | 307,806 | 61.56 | 803,064 | 160.61 | 1,657,361 | 1,969,542 | 952,719 |
| `twap` | 297,368 | 59.47 | 1,195,620 | 239.12 | 2,256,378 | 2,754,896 | 1,726,875 |
| `vwap_u_shape` | 293,717 | 58.74 | 1,148,326 | 229.67 | 2,194,348 | 2,646,881 | 1,612,370 |
| `aggressive_front_loaded` | 331,944 | 66.39 | 532,726 | 106.55 | 1,233,474 | 1,437,051 | 615,741 |

## Key Findings & Modeling Caveats

- **Exact closed-form verification:** Across 6 orders of magnitude of `lambda` (`1e-9` to `1e-5`, `kappa*T` from `0.096` to `9.471`), Monte Carlo means agree with closed-form `E[IS]` within `|z| <= 0.37` and `Std[IS]` within `0.46%`.
- **Linear-impact optimality:** Under constant-liquidity linear impact at `lambda=1.0e-06`, `almgren_chriss` achieves the lowest utility (`$1,575,084` vs `$2,068,033` for `twap`, `$2,026,079` for `vwap_u_shape`, and `$1,935,169` for `aggressive_front_loaded`) as well as the lowest `P95 IS` (`$2,249,345`) and `CVaR95 IS` (`$2,601,180`).
- **Model misspecification under square-root impact:** Because square-root temporary impact produces sublinear (`v^{1/2}`) marginal impact (total cost `~ n^{3/2}` rather than `n^2`), aggressive front-loading incurs far less incremental penalty than the quadratic linear-impact model assumes, dropping `aggressive_front_loaded` utility to `$626,008` (constant) and `$615,741` (U-shape) vs `$919,388` and `$952,719` for the linear-optimal `almgren_chriss` schedule.
- **U-shaped intraday liquidity:** Under `V_k = V_daily * N * w_k`, matching participation with `vwap_u_shape` keeps `v_k / V_k` constant across slices and minimizes expected square-root temporary impact by Jensen's inequality (`$293,717` vs `$297,368` `twap`, `$307,806` `almgren_chriss`, and `$331,944` `aggressive_front_loaded`).
- **Caveats:** Arithmetic Brownian motion permits negative prices on extreme tail paths, trade sizes are continuous (no lot rounding), and real markets exhibit transient propagator decay, stochastic volatility, and adaptive venue liquidity absent from this synthetic simulator.
