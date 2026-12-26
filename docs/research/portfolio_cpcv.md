# Portfolio Allocation, CPCV & Overfitting Diagnostics (`portfolio_cpcv`)

> **Disclaimer:** Synthetic simulation for research only, not stock-market guarantees or financial advice.

## Overview

`quant_finance_lab.portfolio_cpcv` provides a self-contained, pure-NumPy research toolkit covering:

1. **Portfolio Allocation Suite** (`OMP_NUM_THREADS=1`, zero SciPy dependency)
   - **Equal Weight (`1/N`)**: Baseline uniform allocation with lowest Herfindahl concentration ($1/N$).
   - **Ledoit-Wolf Shrinkage Covariance (2004)**: Analytical shrinkage toward the scaled identity target $\mu I$ ($\mu = \operatorname{tr}(S)/N$), guaranteeing positive-definiteness even when $T < N$.
   - **Minimum Variance (GMV & Long-Only)**: Closed-form unconstrained solution and spectral projected gradient (exact simplex projection + quadratic line search) for long-only simplex constraints.
   - **Risk Parity (ERC & General Budgets)**: Convex Spinu (2013) / Griveau-Billion et al. (2013) cyclical coordinate descent solving $\min_{y>0} \frac{1}{2} y^\top \Sigma y - \sum_i b_i \ln y_i$ with incremental $\Sigma y$ updates.
   - **Hierarchical Risk Parity (HRP, López de Prado 2016)**: Pure-NumPy correlation-distance ($d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$) single-linkage agglomerative clustering, iterative-DFS quasi-diagonalization, and inverse-variance recursive bisection.

2. **Leak-Free Cross-Validation Toolkit**
   - **Purged K-Fold**: Removes every training sample whose label evaluation interval $[i, t_1(i)]$ intersects any test interval $[j, t_1(j)]$, plus an optional post-test embargo window.
   - **Combinatorial Purged Cross-Validation (CPCV)**: Enumerates all $\binom{N}{k}$ contiguous test-group combinations, applies purge + embargo independently per contiguous test block (avoiding spurious purging of interior valid groups), and reconstructs all $\phi(N, k) = \binom{N-1}{k-1}$ complete non-overlapping backtest paths.
   - **Leakage Auditor (`count_label_overlaps`)**: Exhaustively checks pairwise label-interval overlap and post-test embargo compliance.

3. **Backtest Overfitting & Selection-Bias Diagnostics**
   - **Probability of Backtest Overfitting (PBO, Bailey et al. 2017)**: CSCV across all $\binom{S}{S/2}$ splits of a $(T, M)$ trial matrix using cancellation-free block moment aggregation and average-tie rank logits $\lambda_c = \ln(\omega_c / (1 - \omega_c))$.
   - **Probabilistic Sharpe Ratio (PSR) & Deflated Sharpe Ratio (DSR, Bailey & López de Prado 2014)**: Adjusts per-period Sharpe significance for sample length, skewness ($\hat{\gamma}_3$), Pearson kurtosis ($\hat{\gamma}_4$, 3 for Gaussian), and multiple-testing inflation via the expected maximum Sharpe $E[\max_m \widehat{\text{SR}}_m]$ across $M$ trials. Pure-NumPy Acklam normal inverse CDF approximation (`< 1e-8` error across tails).

## Honest Walk-Forward Benchmark Results

Executed via:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -m quant_finance_lab.portfolio_cpcv
```

### Out-of-Sample Portfolio Allocation (Clustered Regime Panel)
Train: 800 days | OOS Test: 800 days | Assets: 8 | Ledoit-Wolf shrinkage delta: 0.0110

| Allocator | OOS Ann. Vol (%) | OOS Sharpe | Max DD (%) | HHI Conc. | Max RC Dev |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal Weight (1/N) | 16.79 | +0.68 | 23.07 | 0.125 | 0.0627 |
| Min Variance (LW) | 14.38 | +1.20 | 13.16 | 0.376 | 0.4301 |
| Risk Parity (ERC) | 15.76 | +0.85 | 20.70 | 0.132 | 0.0000 |
| HRP (NumPy) | 15.17 | +1.00 | 18.36 | 0.155 | 0.0848 |

- **Min Variance (LW)** achieves the lowest out-of-sample volatility (14.38%) and drawdown (13.16%) but concentrates heavily (`HHI = 0.376`).
- **Risk Parity (ERC)** achieves exact equal risk contribution (`Max RC Dev = 0.0000`) while staying nearly uniform (`HHI = 0.132`).
- **HRP** sits cleanly between MinVar and ERC on volatility (15.17%), drawdown (18.36%), and concentration (`HHI = 0.155`) without inverting the covariance matrix.

### Label-Overlap Leakage Audit (H=5 Horizon, Embargo=5)

| Scheme | Splits | Backtest Paths | Overlapping/Violating Pairs |
| --- | ---: | ---: | ---: |
| Naive K-Fold (no purge) | 5 | 1 | 80 |
| Purged K-Fold + Embargo | 5 | 1 | 0 |
| CPCV (N=6, k=2) + Embargo | 15 | 5 | 0 |

### Walk-Forward Comparison: Planted Regime/Factor Signal

On synthetic two-regime Markov switching data with persistent causal momentum (`AR(1) = 0.85`) and regime rotation observed at $t-1$:

| Strategy | OOS Ann. Ret (%) | OOS Sharpe | Max DD (%) | PSR (vs 0) |
| --- | ---: | ---: | ---: | ---: |
| Zero-Return Baseline | +0.00 | +0.00 | 0.00 | 0.500 |
| Buy & Hold (1/N) | +14.22 | +0.83 | 26.00 | 0.964 |
| Ridge (Causal+Factor) | +17.97 | +1.92 | 14.20 | 1.000 |
| Momentum (20d) | +7.94 | +1.19 | 7.84 | 0.995 |
| Mean Reversion (5d) | -15.40 | -1.60 | 57.70 | 0.000 |

### Walk-Forward Comparison: Pure Random Walk (Zero True Edge)

On zero-drift i.i.d. Gaussian returns matched in covariance, the exact same walk-forward pipeline shows **no reliable OOS edge**:

| Strategy | OOS Ann. Ret (%) | OOS Sharpe | Max DD (%) | PSR (vs 0) |
| --- | ---: | ---: | ---: | ---: |
| Zero-Return Baseline | +0.00 | +0.00 | 0.00 | 0.500 |
| Buy & Hold (1/N) | +5.34 | +0.40 | 23.30 | 0.807 |
| Ridge (Causal) | -1.54 | -0.53 | 9.14 | 0.127 |
| Momentum (20d) | -0.24 | -0.06 | 9.34 | 0.449 |
| Mean Reversion (5d) | +0.91 | +0.13 | 15.91 | 0.610 |

### Selection-Bias Diagnostics: PBO & Deflated Sharpe Ratio (M=40 Trials)

| Scenario | Naive Best Ann. SR | E[max SR_0] Ann. | DSR | PBO (CSCV S=8) | P(OOS Loss) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pure Random Walk (trial #17) | +0.89 | +0.83 | 0.565 | 0.486 | 0.500 |
| Planted Factor + 39 Noise Trials | +3.29 | +1.85 | 1.000 | 0.000 | 0.000 |

Searching 40 noisy heuristics on a pure random walk manufactures a naive best annualized Sharpe of `+0.89`, which sits directly beside the null expected maximum `E[max SR_0] = +0.83`: **DSR falls to 0.565** (no statistical significance above chance) and **PBO = 0.486** (~50% probability that the in-sample winner ranks below the median out-of-sample, with 50% probability of an OOS loss).

## Key Caveats

- All returns, regimes, and factor series are synthetically generated; real markets exhibit transaction costs, slippage, borrow constraints, non-stationarity, structural breaks, and fat tails far beyond Gaussian simulations.
- Synthetic planted-factor performance verifies estimator mechanics and leak-free plumbing — it is **not** evidence of live trading profitability.
- **Not financial advice.**
