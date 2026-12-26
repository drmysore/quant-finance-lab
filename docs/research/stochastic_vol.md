# Stochastic Volatility & Option Pricing Research Note

> **Disclaimer:** Synthetic simulation for research only, not financial or trading advice.

## Scope

[`stochastic_vol.py`](file:///home/antigravity/drmysore/quant-finance-lab/src/quant_finance_lab/stochastic_vol.py) implements a pure-NumPy, CPU-only (`OMP_NUM_THREADS=1`, no SciPy dependency) toolkit for:

1. **Black-Scholes-Merton (BSM)** exact European option pricing with continuous dividend yield $q$, analytical Greeks (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`), put-call parity check, central finite-difference Greeks parity verification, and Newton-Raphson / Brent implied volatility solvers (plus a safeguarded `newton_brent` hybrid).
2. **Heston stochastic volatility Monte Carlo** with antithetic variates under both:
   - Lord-Koekkoek-van Dijk (2010) **full-truncation Euler** discretization, and
   - Andersen (2008) **quadratic-exponential (QE)** scheme with discrete-time martingale correction $K_0^*$,
   plus multi-maturity implied volatility smile/skew surface extraction using OTM options (puts for $K < F_T$, calls for $K \ge F_T$).
3. **GARCH(1,1) simulation, exact recursive Gaussian QMLE, and out-of-sample 1-step volatility forecasting** comparing fitted GARCH(1,1) against constant-variance and EWMA (RiskMetrics $\lambda = 0.94$) baselines on both Patton (2011) QLIKE and variance MSE.

## Mathematical Formulation

### Black-Scholes-Merton

With continuous dividend yield $q$ and $d_1 = \frac{\ln(S/K) + (r - q + \frac{1}{2}\sigma^2)T}{\sigma\sqrt{T}}$, $d_2 = d_1 - \sigma\sqrt{T}$:

- $C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2)$, $P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)$.
- Put-call parity residual: $(C - P) - (S e^{-qT} - K e^{-rT})$.
- The standard normal CDF $N(x) = \frac{1}{2}\operatorname{erfc}(-x / \sqrt{2})$ is evaluated via Python's exact `math.erfc` (full IEEE 754 float64 precision) to avoid approximation drift in finite-difference Gamma and deep-OTM root finding.
- Implied volatility solves $V(\sigma) = V_{\text{mkt}}$ after verifying no-arbitrage bounds; `newton_brent` starts from a Corrado-Miller/Brenner-Subrahmanyam estimate and falls back to Brent's method if Newton stalls on tiny Vega or exits the positive volatility domain.

### Heston Stochastic Volatility

Under the risk-neutral measure $\mathbb{Q}$:

$$dS_t = (r - q) S_t \, dt + \sqrt{v_t} S_t \, dW_t^S, \quad dv_t = \kappa (\theta - v_t) \, dt + \xi \sqrt{v_t} \, dW_t^v, \quad d\langle W^S, W^v \rangle_t = \rho \, dt$$

- The Feller ratio $2\kappa\theta / \xi^2$ determines whether variance stays strictly positive in continuous time. In the benchmark ($2 \times 2.0 \times 0.04 / 0.5^2 = 0.64 < 1$), Feller is violated, testing both full-truncation clamping and the QE exponential branch ($\psi > \psi_c = 1.5$).
- Andersen QE matches exact conditional variance moments $(m, s^2)$ and applies the exact martingale correction $K_0^*$ for both quadratic ($\psi \le 1.5$) and exponential ($\psi > 1.5$) regimes so that $\mathbb{E}[S_{t+\Delta t} \mid v_t] = S_t e^{(r-q)\Delta t}$ whenever the MGF regularity condition holds.
- Antithetic pairs $(Z_v, Z_\perp)$ and $(-Z_v, -Z_\perp)$ reduce Monte Carlo variance.

### GARCH(1,1) QMLE & Forecasting

For demeaned returns $\epsilon_t = r_t - \mu$:

$$\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2, \quad \omega > 0,\; \alpha \ge 0,\; \beta \ge 0,\; \alpha + \beta < 1$$

- Exact Gaussian negative log-likelihood $\sum_{t=1}^T \frac{1}{2}[\ln(2\pi) + \ln \sigma_t^2 + \epsilon_t^2 / \sigma_t^2]$ is differentiated analytically via forward sensitivity recursions for $(\partial \sigma_t^2 / \partial \omega, \partial \sigma_t^2 / \partial \alpha, \partial \sigma_t^2 / \partial \beta)$.
- Unconstrained optimization uses an exponential map for $\omega$ and a scaled softmax map for $(\alpha, \beta)$ enforcing $\alpha + \beta \le 0.9999$, solved with multi-start BFGS and Armijo backtracking line search.
- Out-of-sample evaluation uses zero look-ahead: parameters, mean, and initial variance are fitted solely on the training window; only realized past returns update the 1-step-ahead variance recursion on the test window.
- Forecast losses use Patton (2011) QLIKE ($\frac{1}{N}\sum[\ln \hat{h}_t + y_t / \hat{h}_t]$, safe when $y_t = r_t^2 = 0$) and MSE ($\frac{1}{N}\sum(\hat{h}_t - y_t)^2$).

## Verified CPU Benchmark Results

Executed with:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_stochastic_vol.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -c "from quant_finance_lab.stochastic_vol import run_benchmark; print(run_benchmark())"
```

Result: `25 passed in 13.33s`.

### Black-Scholes-Merton Exactness & IV Recovery
- Reference call price (S=100, K=105, T=0.75, r=0.04, q=0.015, vol=0.22): `6.205391`
- Put-call parity residual: `0.000e+00`
- Max analytical vs central-FD Greek relative error: `2.931e-08`
- IV recovery error (Newton-Raphson): `2.776e-16`
- IV recovery error (Brent): `7.022e-15`
- Wall time: `12.04 ms`

### Heston Stochastic Volatility MC (Antithetic Variates)
- Params: `S0=100, v0=0.04, r=0.03, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7` (Feller ratio `0.64`)
- Full-Truncation Euler (`T=1.0`, 20,000 paths, 80 steps): `E[S_T]=103.2203` vs `exp=103.0455` (`rel_err=1.697e-03`, `z=1.31`, `273.8 ms`)
- Andersen QE (`T=1.0`, 20,000 paths, 80 steps): `E[S_T]=103.1812` vs `exp=103.0455` (`rel_err=1.317e-03`, `z=1.02`, `495.0 ms`)

| T (yr) | K=80 | K=90 | K=100 | K=110 | K=120 | Skew (K80-K120) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 26.41 | 22.82 | 19.10 | 15.80 | 14.82 | +11.59 |
| 1.00 | 23.38 | 20.83 | 18.40 | 16.56 | 14.94 | +8.44 |

### GARCH(1,1) Exact Gaussian QMLE & OOS Forecast Comparison
- True params: `omega=1.50e-06, alpha=0.0900, beta=0.8800` (persistence `0.9700`)
- QMLE params: `omega=8.39e-07, alpha=0.0618, beta=0.9207` (persistence `0.9825`, `converged=True`, 20 iters, `1645.5 ms`)
- Split: 2,000 train / 1,000 OOS test observations (zero look-ahead)

| Model | QLIKE ($r^2$ proxy) | MSE ($r^2$ proxy) | QLIKE (latent $\sigma^2$) | MSE (latent $\sigma^2$) |
| :--- | ---: | ---: | ---: | ---: |
| GARCH(1,1) QMLE | -9.056290 | 4.575e-09 | -9.053796 | 1.939e-11 |
| EWMA ($\lambda=0.94$) | -9.035348 | 4.649e-09 | -9.046991 | 4.388e-11 |
| Constant variance | -9.010116 | 4.785e-09 | -8.977076 | 4.047e-10 |

## Limitations

- All data in tests and benchmarks are synthetic; real equity/index returns exhibit fat tails (Student-$t$ innovations), jumps, leverage asymmetry (e.g., GJR-GARCH / EGARCH), and intraday microstructure effects not modeled here.
- Pure-Python recursion loops in `garch11_nll_and_grad` and `math.erfc` fallback in the QE exponential branch are tuned for research clarity and correctness rather than ultra-low-latency production pricing.
- Heston prices are estimated via Monte Carlo (not semi-analytical Fourier/COS inversion), so deep wings carry finite sampling error.
