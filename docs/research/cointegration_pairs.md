# Cointegration Pairs Trading & Kalman Dynamic Hedge (`cointegration_pairs`)

> **Disclaimer:** Synthetic simulation for research only, not financial or trading advice.

## Overview

`quant_finance_lab.cointegration_pairs` is a pure-NumPy, CPU-only (`OMP_NUM_THREADS=1`, zero SciPy dependency) research toolkit implementing:

1. **Engle-Granger Two-Step Cointegration Test (`engle_granger_test`, `adf_test`)**
   - Step 1 fits the cointegrating regression $y_t = \alpha + \beta x_t + e_t$ (or with linear trend for `regression="ct"`) via SVD least squares (`np.linalg.lstsq`).
   - Step 2 runs a pure-NumPy Augmented Dickey-Fuller (ADF) test with no deterministic terms on the residual series $e_t$:
     $$\Delta e_t = \gamma e_{t-1} + \sum_{j=1}^{p} \phi_j \Delta e_{t-j} + u_t$$
     evaluating candidate lag orders $0 \le p \le p_{\max}$ on an identical trimmed sample so AIC/BIC comparisons are strictly consistent.
   - Significance is judged against **MacKinnon (1991) Table 1** approximate finite-sample response-surface critical values:
     $$C(T) = \beta_\infty + \frac{\beta_1}{T} + \frac{\beta_2}{T^2}$$
     Citation: MacKinnon, J. G. (1991), *"Critical Values for Cointegration Tests,"* in R. F. Engle & C. W. J. Granger (eds.), *Long-Run Economic Relationships*, Oxford University Press, Table 1. Both $N=1$ (standard ADF) and $N=2$ (Engle-Granger two-variable cointegration residual) coefficients are shipped explicitly; outputs report significance bands (`< 0.01`, `0.01-0.05`, `0.05-0.10`, `>= 0.10`) rather than claiming exact MacKinnon (1996/2010) distribution-function p-values.

2. **Ornstein-Uhlenbeck MLE Half-Life Estimator (`estimate_ou_half_life`)**
   - Fits the exact discrete-time conditional Gaussian transition of $ds_t = \theta(\mu - s_t)\,dt + \sigma\,dW_t$:
     $$s_{t+1} = c + \phi s_t + \varepsilon_t, \qquad \phi = e^{-\theta \Delta t}, \quad c = \mu(1 - \phi), \quad \sigma_\varepsilon^2 = \frac{\sigma^2}{2\theta}(1 - \phi^2)$$
   - Uses closed-form MLE (variance denominator $n$, not $n-2$) to recover $\hat{\theta} = -\ln(\hat{\phi})/\Delta t$, $\hat{\mu}$, $\hat{\sigma}$, stationary std $\sigma_{\text{stat}}$, and half-life $t_{1/2} = \ln(2)/\hat{\theta}$, with explicit non-mean-reverting ($\hat{\phi} \ge 1$) and oscillatory ($\hat{\phi} \le 0$) handling.

3. **Online Kalman Filter Dynamic Hedge Ratio Tracker (`kalman_filter_hedge`, `calibrate_kalman_params`)**
   - Random-walk state space $\mathbf{w}_t = [\alpha_t, \beta_t]^\top$ with $\mathbf{w}_t = \mathbf{w}_{t-1} + \boldsymbol{\omega}_t$, $\boldsymbol{\omega}_t \sim \mathcal{N}(0, \operatorname{diag}(q_\alpha, q_\beta))$, and observation $y_t = \mathbf{h}_t^\top \mathbf{w}_t + \nu_t$, $\nu_t \sim \mathcal{N}(0, R)$.
   - Uses **Joseph-form** covariance updates for guaranteed symmetry and positive semi-definiteness.
   - At each step $t$, `pred_spread[t]` and `z_score[t] = e_t / sqrt(S_t)` are strictly one-step-ahead predictive quantities computed *before* incorporating $y_t$ into the state update. `filt_beta[t]` is updated using $(x_t, y_t)$ and held strictly forward over $(t, t+1]$.
   - Inside `backtest_kalman_pairs`, log-prices are causally centered at bar 0 (`x - x[0]`, `y - y[0]`) to decouple intercept and slope conditioning without look-ahead, and `calibrate_kalman_params` anchors `obs_var` on drift-invariant `Var(diff(y_train))` strictly on the training window with a slow intercept ($q_\alpha = 10^{-7}$) so mean-reverting spread levels are preserved rather than absorbed into one-step intercept moves.

4. **Strictly Causal Walk-Forward Backtester**
   - Compares three strategies on identical out-of-sample windows `[train_size, T-1]` with **exact unit gross exposure** (`|w_y| + |w_x| = 1` when active, `0` when flat), simple asset returns, and explicit proportional transaction costs (`cost_bps * 1e-4 * (|Δw_y| + |Δw_x|)`):
     - **(a) Kalman Dynamic Hedge** (causal z-score entries/exits/stop-loss, dynamic $\hat{\beta}_{t|t}$).
     - **(b) Static OLS Hedge** (frozen training-window $\hat{\alpha}, \hat{\beta}, \hat{\mu}_s, \hat{\sigma}_s$).
     - **(c) Buy & Hold (50/50)** equal-weight baseline.

## Reproducible Benchmark Results

Executed via:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -m quant_finance_lab.cointegration_pairs
```

Setup: `T=1500` (`train=500`, `oos=999`), `entry_z=2.0`, `exit_z=0.5`, `stop_z=4.5`, `cost_bps=5.0` bps per leg notional traded, unit gross exposure (`|w_y|+|w_x|=1`).

### Scenario 1: Cointegrated Pair with Structural Hedge-Ratio Drift (`seed=42`)
- Structural DGP (centered at $\ln P_{x,0}$ so drift varies factor sensitivity without injecting artificial price drift): $\beta_t$ drifts linearly from `1.0` to `1.6`; OU spread $\theta=0.08$ (true half-life `8.66d`), $\sigma=0.018$.
- Train (`0:500`) Engle-Granger ADF t=`-4.635` (5% crit=`-3.350`, band=`< 0.01`, coint@5%=`True`, lag=`0`), OU phi=`0.9177`, half-life=`8.07d`.
- Full (`0:1500`) Engle-Granger ADF t=`-5.793` (5% crit=`-3.342`, band=`< 0.01`, coint@5%=`True`, lag=`0`), OU phi=`0.9554`, half-life=`15.21d`.
- Kalman params (train-only MLE): `q_alpha=1.0e-07`, `q_beta=1.0e-04`, `obs_var=9.7443e-04`.
- OOS hedge-ratio RMSE vs true `beta_t`: Kalman=`0.0930` vs Static OLS=`0.4357`.

| Strategy | OOS Ann. Ret (%) | OOS Vol (%) | Post-Cost Sharpe | Max DD (%) | Cost Drag (%) | Turnover/d | Trades | In-Mkt (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kalman Dynamic Hedge | +5.67 | 4.26 | +1.33 | 3.26 | 1.72 | 0.035 | 17 | 10.9 |
| Static OLS Hedge | +5.35 | 7.27 | +0.74 | 6.34 | 0.70 | 0.014 | 7 | 22.4 |
| Buy & Hold (50/50) | -4.45 | 32.57 | -0.14 | 55.56 | 0.05 | 0.001 | 1 | 100.0 |

### Scenario 2: Spurious Independent Random-Walk Control (`seed=123`)
- Train (`0:500`) Engle-Granger ADF t=`-1.936` (5% crit=`-3.350`, band=`>= 0.10`, coint@5%=`False`, lag=`0`), OU phi=`0.9847`, half-life=`44.84d`.
- Full (`0:1500`) Engle-Granger ADF t=`-2.164` (5% crit=`-3.342`, band=`>= 0.10`, coint@5%=`False`, lag=`0`), OU phi=`0.9937`, half-life=`110.43d`.
- Kalman params (train-only MLE): `q_alpha=1.0e-07`, `q_beta=1.0e-04`, `obs_var=4.7144e-04`.

| Strategy | OOS Ann. Ret (%) | OOS Vol (%) | Post-Cost Sharpe | Max DD (%) | Cost Drag (%) | Turnover/d | Trades | In-Mkt (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kalman Dynamic Hedge | -5.00 | 11.83 | -0.42 | 32.40 | 5.18 | 0.104 | 49 | 43.0 |
| Static OLS Hedge | -1.40 | 8.60 | -0.16 | 19.99 | 0.20 | 0.004 | 2 | 26.2 |
| Buy & Hold (50/50) | +3.83 | 16.80 | +0.23 | 31.70 | 0.05 | 0.001 | 1 | 100.0 |

### Multi-Seed Robustness Summary (20 Seeds Each, Post-Cost Sharpe)

| Scenario | Kalman Mean SR (Std) | Static OLS Mean SR (Std) | Buy & Hold Mean SR (Std) | Extra Diagnostic |
| :--- | ---: | ---: | ---: | :--- |
| Cointegrated + Drift | +1.37 (0.53) | +0.76 (0.60) | +0.23 (0.55) | Hedge RMSE: KF=0.1286 vs OLS=0.2661 |
| Spurious Random Walks | -0.02 (0.57) | -0.00 (0.45) | +0.33 (0.41) | EG@5% false positives: 0/20 |

## Key Caveats

- **Synthetic simulation for research only, not financial or trading advice.**
- Single-seed backtests on spurious random walks exhibit high variance (std `~0.57` annualized Sharpe across 20 seeds), so a lucky positive single run can mislead without null controls and multi-seed validation.
- Real pairs face borrow/locate fees, hard-to-borrow recalls, discrete tick/lot rounding, market impact, earnings gaps, delistings, and permanent cointegration breakdown not captured by a Gaussian OU simulation.
- MacKinnon (1991) response-surface values are finite-sample approximations for `N=1`/`N=2` and should not be conflated with exact MacKinnon (1996/2010) p-value distribution tables.
