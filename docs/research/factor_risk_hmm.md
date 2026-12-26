# Gaussian HMM Regime Detection & Barra Multi-Factor Risk Model (`factor_risk_hmm`)

> **Disclaimer:** **Synthetic simulation for research only, not financial or trading advice.**

## Overview

`quant_finance_lab.factor_risk_hmm` provides a self-contained, pure-NumPy (`OMP_NUM_THREADS=1`, zero SciPy / scikit-learn) reference implementation covering:

1. **Numerically Stable Gaussian Hidden Markov Model (HMM)**
   - **Forward-Backward Algorithm**: Overflow/underflow-safe Rabiner scaled Forward-Backward with log-max emission shifting (mathematically identical to pure log-space Forward-Backward, verified to `< 1e-12` on `log_alpha`, `log_beta`, `log_likelihood`, `gamma`, and `xi_sum`), with automatic fallback to pure log-space (`_forward_backward_logspace`) whenever structural zero probabilities or underflowed scaling constants occur.
   - **Baum-Welch EM Estimation**: Multi-start initialization (dispersion-ordered quantile seeding + k-means++-style probabilistic seeding and sticky Dirichlet transitions), configurable diagonal/full covariance support, eigenvalue/variance floor (`min_var`), optional transition smoothing (`trans_prior`), and per-iteration log-likelihood monotonicity auditing (`min_ll_delta`, `is_monotone`).
   - **Viterbi Decoding**: Log-space dynamic programming recovering the globally most probable latent state path and exact joint log-probability.
   - **Permutation-Aligned Evaluation**: Exact optimal label permutation matching (`itertools.permutations` for $K \le 8$, greedy fallback otherwise) reporting accuracy, balanced accuracy, parameter MAE, transition matrix MAE/Frobenius error, and average regime run durations.
   - **Synthetic Regime Series & Control**: A canonical 3-regime daily market series (`low_vol_bull`, `choppy_mean_revert`, `high_vol_bear`) paired with an unconditional-moment-matched 1-regime i.i.d. Gaussian control to verify BIC model selection.

2. **Barra-Style Multi-Factor Risk Model**
   - **Cross-Sectional Decomposition**: Solves $R = B f + \varepsilon$ cross-sectionally per date via OLS or 2-pass inverse-idiosyncratic-variance WLS (given exposures $B \in \mathbb{R}^{N \times K}$).
   - **Factor & Specific Covariance Structure**: Estimates factor covariance $F = \operatorname{Cov}(\hat{f})$, diagonal specific variance $D = \operatorname{diag}(d)$, and model-implied asset covariance $\Sigma_{\text{model}} = B F B^\top + D$.
   - **Exact Portfolio Variance Attribution**: For portfolio weights $w \in \mathbb{R}^N$ with factor exposures $b_p = B^\top w$:
     - Systematic variance: $\sigma_{\text{sys}}^2 = b_p^\top F b_p$
     - Idiosyncratic variance: $\sigma_{\text{idio}}^2 = \sum_i w_i^2 d_i$
     - Per-factor Euler variance contributions: $C_k = b_{p,k}(F b_p)_k$, satisfying $\sum_k C_k = \sigma_{\text{sys}}^2$ (`100.00%` of systematic variance) and $\sum_k C_k + \sigma_{\text{idio}}^2 = w^\top \Sigma_{\text{model}} w$ (`100.00%` of total variance) to machine precision.
     - Per-factor volatility contributions $RC_k = C_k / \sigma_p$ and per-asset Euler variance contributions $w_i (\Sigma_{\text{model}} w)_i$.

## Benchmark Results

Executed via:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -m quant_finance_lab.factor_risk_hmm
```

Setup: Pure-NumPy CPU (`OMP_NUM_THREADS=1`, zero SciPy/sklearn). HMM benchmark: `T=2400` daily synthetic returns (`n_init=5`, `max_iter=150`, `tol=1e-5`, `seed=42`). Barra factor panel: `T=1000` days, `N=40` assets, `K=5` factors (`wls`), regime-modulated by a 3-regime latent market path. Elapsed: `76.05s`.

*(In the Barra tables below, `Var Contrib (bps²)` reports daily variance in squared basis points, where $1\text{ bp}^2 = 10^{-8}$.)*

### HMM Unsupervised Regime Recovery (3-Regime Market Series)

Viterbi permutation-aligned accuracy: **`86.33%`** (balanced: `86.70%`), transition matrix MAE: **`0.0043`** (Frobenius: `0.0150`), mean MAE: `2.86` bps/d, vol MAE: `0.48%` ann, EM monotone: `True` (`min dLL = +7.59e-06`).

| Regime | True Mean (bps/d) | Est Mean (bps/d) | True Vol (% ann) | Est Vol (% ann) | True Avg Dur (d) | Est Avg Dur (d) |
|:---|---:|---:|---:|---:|---:|---:|
| `low_vol_bull` | +12.00 | +15.38 | 7.94 | 8.18 | 32.0 | 52.8 |
| `choppy_mean_revert` | +0.00 | -4.91 | 18.26 | 17.65 | 22.1 | 35.6 |
| `high_vol_bear` | -24.00 | -23.69 | 38.10 | 38.68 | 23.3 | 33.2 |

*(Note: Viterbi decoding favors the single highest-probability path, smoothing away brief low-posterior excursions into adjacent overlapping regimes; estimated average run durations are therefore slightly longer than the raw simulated Markov chain durations.)*

### HMM Model Selection: 3-Regime Series vs 1-Regime i.i.d. Control

BIC selects **`K=3`** on the 3-regime market series and **`K=1`** on the moment-matched 1-regime i.i.d. Gaussian control.

| Series | K | Log-Lik | Params | AIC | BIC | EM Iters | Min ΔLL | Monotone |
|:---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 3-Regime Market | `1` | 6744.61 | 2 | -13485.21 | -13473.65 | 1 | +0.00e+00 | yes |
| 3-Regime Market | `2` | 7285.53 | 7 | -14557.05 | -14516.57 | 42 | +5.90e-06 | yes |
| 3-Regime Market | `3` (best BIC) | 7387.50 | 14 | -14746.99 | -14666.03 | 45 | +7.59e-06 | yes |

| Series | K | Log-Lik | Params | AIC | BIC | EM Iters | Min ΔLL | Monotone |
|:---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1-Regime i.i.d. Control | `1` (best BIC) | 6739.00 | 2 | -13474.00 | -13462.44 | 1 | +0.00e+00 | yes |
| 1-Regime i.i.d. Control | `2` | 6742.18 | 7 | -13470.36 | -13429.88 | 112 | +8.75e-06 | yes |
| 1-Regime i.i.d. Control | `3` | 6743.62 | 14 | -13459.24 | -13378.28 | 151 | +2.59e-03 | yes |

### Barra-Style Factor Risk Model & Exact Variance Attribution (Equal-Weight Portfolio)

Mean cross-sectional WLS `R^2`: **`0.491`**, relative Frobenius gap `||Sigma_model - Sigma_sample||_F / ||Sigma_sample||_F = 0.0976`, EW exact attribution residual: **`0.00e+00`**.

| Component | Exposure | Var Contrib (bps²) | Vol Contrib (% ann) | % of Systematic | % of Total |
|:---|---:|---:|---:|---:|---:|
| Factor: `Market` | +0.999 | 14289.74 | +18.66 | +100.00% | +96.72% |
| Factor: `Value` | +0.000 | 0.00 | +0.00 | +0.00% | +0.00% |
| Factor: `Momentum` | -0.000 | 0.00 | +0.00 | +0.00% | +0.00% |
| Factor: `Size` | +0.000 | 0.00 | +0.00 | +0.00% | +0.00% |
| Factor: `Quality` | -0.000 | 0.00 | +0.00 | +0.00% | +0.00% |
| **Systematic Subtotal** | — | 14289.74 | 18.66 | 100.00% | 96.72% |
| Idiosyncratic (`D`) | — | 485.24 | 0.63 | — | 3.28% |
| **Total Portfolio** | — | 14774.98 | 19.30 | — | 100.00% |

### Exact Variance Attribution: Factor-Tilted Long-Short Portfolio (Value + Momentum)

Long-short exact attribution residual: **`1.36e-20`** (hedged factor exposures can produce negative diversifying Euler terms while still summing strictly to `100.00%`).

| Component | Exposure | Var Contrib (bps²) | Vol Contrib (% ann) | % of Systematic | % of Total |
|:---|---:|---:|---:|---:|---:|
| Factor: `Market` | -0.045 | 29.24 | +0.07 | +0.78% | +0.65% |
| Factor: `Value` | +1.062 | 2245.10 | +5.30 | +59.64% | +49.68% |
| Factor: `Momentum` | +0.742 | 1294.86 | +3.06 | +34.39% | +28.65% |
| Factor: `Size` | -0.446 | 171.00 | +0.40 | +4.54% | +3.78% |
| Factor: `Quality` | +0.091 | 24.49 | +0.06 | +0.65% | +0.54% |
| **Systematic Subtotal** | — | 3764.69 | 8.89 | 100.00% | 83.31% |
| Idiosyncratic (`D`) | — | 754.36 | 1.78 | — | 16.69% |
| **Total Portfolio** | — | 4519.05 | 10.67 | — | 100.00% |

### Regime-Conditional Barra Risk Attribution (HMM-Decoded Market Factor Regimes)

| Decoded Regime | Days | EW Ann Vol (%) | Systematic % | Idiosyncratic % | Residual |
|:---|---:|---:|---:|---:|---:|
| `low_vol_bull` | 394 | 10.14 | 92.07% | 7.93% | 6.78e-21 |
| `choppy_mean_revert` | 403 | 17.09 | 95.78% | 4.22% | 1.36e-20 |
| `high_vol_bear` | 203 | 32.39 | 98.09% | 1.91% | 5.42e-20 |

## Key Caveats

- All return series, latent regimes, factor loadings, and specific shocks are synthetically generated. Real financial returns exhibit heavy tails, volatility clustering, asynchronous trading, time-varying factor loadings, and structural breaks outside stationary Gaussian HMM and static-exposure factor assumptions.
- The `choppy_mean_revert` state in the benchmark is modeled as a zero-drift, moderate-volatility Gaussian regime (not an autoregressive switching process) so that the true data-generating process matches the fitted Gaussian HMM for exact identifiability testing.
- **Synthetic simulation for research only, not financial or trading advice.**
