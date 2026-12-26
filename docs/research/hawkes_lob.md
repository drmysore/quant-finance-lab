# Exponential Hawkes Processes and Synthetic Limit Order Book Microstructure

**DISCLAIMER: Synthetic simulation for research only, not financial or trading advice.**

## 1. Overview

This note documents [`quant_finance_lab.hawkes_lob`](../../src/quant_finance_lab/hawkes_lob.py), a self-contained CPU research module (NumPy required; PyTorch optional for autograd verification) covering:

1. **Univariate and bivariate (general $M$-variate) exponential Hawkes processes**:
   - Ogata's thinning simulator with dynamic upper-bound tightening on rejected candidates.
   - Exact recursive $O(N)$ log-likelihood and exact analytical $O(N)$ gradients.
   - Optional PyTorch CPU recursive $O(N)$ log-likelihood (`torch_bivariate_hawkes_loglik`) for autograd checks.
   - Branching matrix $K_{mn} = \alpha_{mn} / \beta_{mn}$ and spectral radius stability criterion $\rho(K) < 1$.
   - Pure-NumPy box-clipped L-BFGS maximum likelihood estimation (MLE) on log-reparameterized parameters.
2. **Synthetic multi-level Limit Order Book (LOB)**:
   - Event-driven 5-level discrete-tick book driven by bivariate Hawkes buy/sell order-flow events (market orders, passive limit additions, cancellations, and mean-reverting background replenishment).
   - Microstructure observables: L1 and multi-level Order Book Imbalance (`OBI`), L1 and multi-level weighted microprice (and microprice skew in ticks), and Cont–Kukanov–Stoikov Order Flow Imbalance (`OFI`, event-level and causal rolling window).
3. **Strictly out-of-sample short-horizon midprice prediction**:
   - Chronological 70/30 split with a purge gap $\ge \max(h, W_{\text{OFI}})$ to prevent label-window overlap between training and test sets.
   - Feature standardization fit on the training split only.
   - Pure-NumPy L2 logistic regression (damped Newton/IRLS) vs. constant train-prior/majority baseline, and closed-form ridge regression vs. zero-return baseline.

## 2. Mathematical Formulation

### Univariate Exponential Hawkes

$$\lambda(t) = \mu + \sum_{t_i < t} \alpha e^{-\beta(t - t_i)}, \quad \mu > 0,\ \alpha \ge 0,\ \beta > 0$$

The process is stationary when the branching ratio satisfies $n = \alpha / \beta < 1$, yielding expected intensity $\bar{\lambda} = \mu / (1 - \alpha/\beta)$. Using the recursion $R_1 = 0$ and $R_i = e^{-\beta(t_i - t_{i-1})}(1 + R_{i-1})$, the exact log-likelihood on $[0, T]$ evaluates in $O(N)$ time:

$$\ell(\mu, \alpha, \beta) = \sum_{i=1}^N \log(\mu + \alpha R_i) - \mu T - \frac{\alpha}{\beta} \sum_{i=1}^N \left(1 - e^{-\beta(T - t_i)}\right)$$

Differentiating the recursion via $D_i = \partial R_i / \partial \beta = e^{-\beta \Delta_i}(D_{i-1} - \Delta_i(1 + R_{i-1}))$ yields exact $O(N)$ analytical gradients.

### Bivariate ($M$-variate) Exponential Hawkes

$$\lambda_m(t) = \mu_m + \sum_{t_j < t} \alpha_{m, c_j} e^{-\beta_{m, c_j}(t - t_j)}, \quad m, c_j \in \{0, \dots, M-1\}$$

The branching matrix is $K_{mn} = \alpha_{mn} / \beta_{mn}$. Stationarity requires $\rho(K) = \max_j |\lambda_j(K)| < 1$, with stationary mean intensity $\bar{\lambda} = (I - K)^{-1}\mu$. The state matrix $R_{mn}$ decays by $e^{-\beta_{mn}\Delta_k}$ between events and increments column $c_k$ by $1$ after recording $\log \lambda_{c_k}(t_k^-)$.

For parameter recovery, `fit_bivariate_hawkes_mle` defaults to a shared decay rate $\beta$ (7 parameters: $\mu_0, \mu_1, \alpha_{00}, \alpha_{01}, \alpha_{10}, \alpha_{11}, \beta$) for better finite-sample identifiability, while also supporting an unconstrained $2 \times 2$ decay matrix (`shared_beta=False`, 10 parameters).

### LOB Microstructure Features

At each event snapshot $k$ (using information strictly $\le k$):

- **Order Book Imbalance (L1)**: $\mathrm{OBI}_1 = (q_{b1} - q_{a1}) / (q_{b1} + q_{a1})$.
- **Multi-level OBI**: exponentially weighted across depth levels ($w_l \propto e^{-0.5 l}$).
- **Weighted Microprice**: $m_{\mathrm{w}} = (q_{b1} p_{a1} + q_{a1} p_{b1}) / (q_{b1} + q_{a1})$, with skew $(m_{\mathrm{w}} - m) / \delta_{\mathrm{tick}}$.
- **Order Flow Imbalance (OFI)** (Cont, Kukanov, and Stoikov 2014):
  $$\mathrm{OFI}_k = \mathbf{1}_{p_b^k \ge p_b^{k-1}} q_b^k - \mathbf{1}_{p_b^k \le p_b^{k-1}} q_b^{k-1} - \mathbf{1}_{p_a^k \le p_a^{k-1}} q_a^k + \mathbf{1}_{p_a^k \ge p_a^{k-1}} q_a^{k-1}$$

## 3. Reproducible Benchmark Results

Command:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -m quant_finance_lab.hawkes_lob
```

### Univariate Exponential Hawkes MLE Recovery

- Events: `5595` on `T=2500` (true `alpha/beta=0.600`, fitted `0.600`, `stable=True`)

| Parameter | True | MLE Estimate | Abs Error | Rel Error |
| --- | ---: | ---: | ---: | ---: |
| `mu` | 0.9000 | 0.8971 | 0.0029 | 0.3% |
| `alpha` | 1.5000 | 1.5620 | 0.0620 | 4.1% |
| `beta` | 2.5000 | 2.6051 | 0.1051 | 4.2% |

### Bivariate Exponential Hawkes MLE Recovery

- Events: `8276` on `T=2000` (true `rho(A/beta)=0.625`, fitted `0.613`, `stable=True`, `converged=True`)

| Parameter | True | MLE Estimate | Abs Error |
| --- | ---: | ---: | ---: |
| `mu_0` | 0.8000 | 0.7951 | 0.0049 |
| `mu_1` | 0.8000 | 0.8086 | 0.0086 |
| `alpha_00` | 1.6000 | 1.4673 | 0.1327 |
| `alpha_01` | 0.4000 | 0.4313 | 0.0313 |
| `alpha_10` | 0.4000 | 0.4013 | 0.0013 |
| `alpha_11` | 1.6000 | 1.5655 | 0.0345 |
| `beta` | 3.2000 | 3.1578 | 0.0422 |

### Synthetic Multi-Level LOB Out-of-Sample Midprice Prediction

- Snapshot events: `10885`, levels/side: `5`, mean spread: `3.13` ticks, mean `|OBI_L1|`: `0.306`, OFI rolling window: `10`.
- Split: chronological 70/30 with purge gap `>= max(horizon, ofi_window)`; scalers fit on train only.

| Horizon (ev) | P(up) | Logit AUC | Base AUC | Logit Brier | Base Brier | Ridge R² (mean) | Zero R² | Non-zero AUC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.153 | 0.678 | 0.500 | 0.1237 | 0.1296 | 0.0490 | -0.0004 | 0.721 |
| 5 | 0.318 | 0.636 | 0.500 | 0.2081 | 0.2187 | 0.0571 | -0.0016 | 0.665 |
| 20 | 0.417 | 0.568 | 0.500 | 0.2409 | 0.2437 | -0.0053 | -0.0066 | 0.563 |
| 50 | 0.409 | 0.557 | 0.500 | 0.2421 | 0.2443 | -0.0250 | -0.0204 | 0.560 |

## 4. Honest Interpretation and Limitations

- **Why short-horizon predictability appears here**: In the simulated LOB, resting queue imbalance and recent OFI mechanically reflect near-term depletion risk under persistent Hawkes order flow. That produces modest positive out-of-sample skill at horizons of 1–5 events (`AUC 0.678 → 0.636`, `R² 0.049 → 0.057`).
- **Rapid horizon decay**: By 20–50 events, book imbalance decays toward noise: `AUC` drops to `0.557–0.568`, Brier improvement over the constant train-prior shrinks to `~0.002`, and Ridge out-of-sample `R²` turns **negative** (`-0.0053` at 20 events, `-0.0250` at 50 events, worse than predicting zero at 50 events).
- **Real-market gap**: This simulator omits latency, queue-position priority, hidden/iceberg liquidity, adverse selection, fees, and regime shifts. Even strong statistical AUC on a synthetic midprice says nothing about net-of-cost profitability in real markets.
- **MLE identifiability**: Exponential kernels with full $M \times M$ distinct decay rates $\beta_{mn}$ are weakly identified on short trajectories; shared decay $\beta$ provides cleaner finite-sample recovery.

## 5. Disclaimer

**Synthetic simulation for research only, not financial or trading advice.**
