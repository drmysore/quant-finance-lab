# Deep Hedging Research Note

> **Disclaimer:** Synthetic simulation for research only, not financial or trading advice.

## Scope

[`deep_hedging.py`](file:///home/antigravity/drmysore/quant-finance-lab/src/quant_finance_lab/deep_hedging.py) implements a CPU-only PyTorch + NumPy (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) version of **Deep Hedging** (Buehler et al., 2019) for a short ATM European call option under proportional transaction costs:

1. **Synthetic market simulation** with strictly disjoint seeds for training, validation, and held-out out-of-sample evaluation:
   - Exact log-Euler **GBM** with antithetic variates.
   - **Heston stochastic volatility** (Andersen 2008 QE scheme with martingale correction), reusing [`quant_finance_lab.stochastic_vol.simulate_heston`](file:///home/antigravity/drmysore/quant-finance-lab/src/quant_finance_lab/stochastic_vol.py) read-only.
2. **Self-financing discrete-time hedging engine** with proportional one-way transaction costs $c S_t |\delta_t - \delta_{t-1}|$ ($\delta_{-1} = 0$, no forced unwind at expiry to match physical call delivery).
3. **Convex risk measures** optimized end-to-end and evaluated strictly out-of-sample:
   - **CVaR-95** ($\alpha = 0.95$) via a smooth $C^1$ Rockafellar-Uryasev (2000) objective with learnable VaR threshold $w$, evaluated with the exact empirical tail risk formula.
   - **Entropic exponential utility risk** $\rho_\lambda(\text{PnL}) = \frac{1}{\lambda} \log \mathbb{E}[\exp(-\lambda \cdot \text{PnL})]$ ($\lambda = 0.50$), stabilized with log-sum-exp.
4. **Pure-neural causal policies** (no hardcoded BSM delta inputs):
   - `no_trade_band` (default): predicts state-dependent target delta and band half-width $(\text{center}_t, b_t)$ in a single batched MLP forward pass across time, then executes the piecewise-linear recurrence $\delta_t = \operatorname{clip}(\delta_{t-1}, \text{center}_t - b_t, \text{center}_t + b_t)$.
   - `recurrent_mlp`: classic semi-recurrent Buehler et al. MLP feeding $\delta_{t-1}$ directly into the network at each step.
5. **Fair head-to-head baselines** starting from the identical frictionless initial option premium $p_0$ (exact BSM price for GBM; training-set discounted MC mean for Heston — never touching test paths):
   - Unhedged short call ($\delta_t \equiv 0$).
   - Discrete **BSM delta hedging** (using true $\sigma$ on GBM and instantaneous $\sqrt{v_t}$ on Heston so baselines observe the same volatility state).
   - Discrete **Leland (1985)** volatility-adjusted delta hedging with one-way cost adjustment $\sigma_L = \sigma \sqrt{1 + \sqrt{8/\pi} \, c / (\sigma \sqrt{\Delta t})}$.

## Mathematical Formulation

For a short European call with strike $K$, maturity $T$, time grid $0 = t_0 < \dots < t_N = T$, and risk-free rate $r$ (benchmark uses $r = 0$):

$$\text{PnL} = p_0 e^{rT} + \sum_{k=0}^{N-1} \delta_k e^{r(T - t_{k+1})} \bigl(S_{k+1} - e^{r\Delta t_k} S_k\bigr) - \sum_{k=0}^{N-1} c S_k |\delta_k - \delta_{k-1}| e^{r(T - t_k)} - (S_N - K)_+$$

Using loss convention $L = -\text{PnL}$ (smaller risk values are better):

- **Rockafellar-Uryasev CVaR**:
  $$\text{CVaR}_\alpha(L) = \min_{w \in \mathbb{R}} \left\{ w + \frac{1}{1 - \alpha} \mathbb{E}\bigl[(L - w)_+\bigr] \right\}$$
  Training replaces $(x)_+$ on $S_0$-normalized loss with the convex $C^1$ quadratic-linear hinge $\phi_\epsilon(x)$ ($\epsilon = 2 \times 10^{-3}$), exact outside $(0, \epsilon)$. Validation checkpointing and test reporting use exact empirical CVaR.
- **Entropic risk measure**:
  $$\rho_\lambda(\text{PnL}) = \frac{1}{\lambda} \log \mathbb{E}\bigl[\exp(-\lambda \cdot \text{PnL})\bigr]$$
  For Gaussian $\text{PnL} \sim \mathcal{N}(\mu, \sigma^2)$, $\rho_\lambda(\text{PnL}) = -\mu + \frac{\lambda}{2}\sigma^2$.

State features at step $t_k$ are strictly causal and contain no BSM delta formula: $\ln(S_k / K) / \sigma_{\text{ref}}$, $\tau_k / T$, $\sqrt{\tau_k / T}$, clipped standardized moneyness $\operatorname{clip}(\ln(S_k / K) / (\sigma_k \sqrt{\tau_k + \Delta t / 4}), -4, 4)$, plus $(\sqrt{v_k}/\sigma_{\text{ref}} - 1, \sqrt{v_k})$ on Heston.

## Verified CPU Benchmark Results

Executed with:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -c "from quant_finance_lab.deep_hedging import run_benchmark; print(run_benchmark())"
```

Setup: short ATM European call (`S0=100.0`, `K=100.0`, `T=30/365`, `n_steps=30`, `r=0.0`), `n_train=4096`, `n_val=1024`, `n_test=8192` (disjoint seeds, strict OOS), `epochs=35`, `batch_size=2048`, `hidden_dim=24`, policy=`no_trade_band` (pure neural, no BSM delta input), `CVaR alpha=0.95`, entropic `lambda=0.50`.

Turnover is mean total shares traded $\mathbb{E}[\sum_t |\delta_t - \delta_{t-1}|]$ per 1 short call.

### GBM Market (`sigma=0.20`, `p0=2.2872`, wall time `63.28 s`)

| Cost c | Strategy | Mean PnL | Std PnL | CVaR-95 | Entropic Risk | Turnover | Mean Cost |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 0.000 | `unhedged` | -0.0369 | 3.5099 | 10.3746 | 6.8590 | 0.000 | 0.0000 |
| 0.000 | `bsm_delta` | -0.0062 | 0.3548 | 0.8156 | 0.0381 | 2.220 | 0.0000 |
| 0.000 | `leland_delta` | -0.0062 | 0.3548 | 0.8156 | 0.0381 | 2.220 | 0.0000 |
| 0.000 | `deep_cvar95` | -0.0075 | 0.3986 | 0.7554 | 0.0462 | 1.812 | 0.0000 |
| 0.000 | `deep_entropic` | -0.0084 | 0.4378 | 0.8102 | 0.0551 | 1.687 | 0.0000 |
| 0.002 | `unhedged` | -0.0369 | 3.5099 | 10.3746 | 6.8590 | 0.000 | 0.0000 |
| 0.002 | `bsm_delta` | -0.4501 | 0.3900 | 1.4233 | 0.4899 | 2.220 | 0.4439 |
| 0.002 | `leland_delta` | -0.4295 | 0.3764 | 1.2652 | 0.4652 | 2.111 | 0.4222 |
| 0.002 | `deep_cvar95` | -0.3455 | 0.4446 | 1.1470 | 0.3933 | 1.684 | 0.3368 |
| 0.002 | `deep_entropic` | -0.2628 | 0.5558 | 1.4261 | 0.3403 | 1.262 | 0.2525 |
| 0.005 | `unhedged` | -0.0369 | 3.5099 | 10.3746 | 6.8590 | 0.000 | 0.0000 |
| 0.005 | `bsm_delta` | -1.1159 | 0.4964 | 2.3838 | 1.1825 | 2.220 | 1.1097 |
| 0.005 | `leland_delta` | -1.0039 | 0.4129 | 1.8919 | 1.0464 | 1.991 | 0.9951 |
| 0.005 | `deep_cvar95` | -0.7354 | 0.5000 | 1.6696 | 0.7962 | 1.451 | 0.7256 |
| 0.005 | `deep_entropic` | -0.4559 | 0.8092 | 2.2293 | 0.6246 | 0.886 | 0.4445 |
| 0.010 | `unhedged` | -0.0369 | 3.5099 | 10.3746 | 6.8590 | 0.000 | 0.0000 |
| 0.010 | `bsm_delta` | -2.2255 | 0.7416 | 4.0408 | 2.3766 | 2.220 | 2.2194 |
| 0.010 | `leland_delta` | -1.8608 | 0.4778 | 2.8475 | 1.9171 | 1.851 | 1.8502 |
| 0.010 | `deep_cvar95` | -1.3144 | 0.5902 | 2.4194 | 1.3988 | 1.303 | 1.3030 |
| 0.010 | `deep_entropic` | -0.7161 | 1.1139 | 3.1779 | 1.0406 | 0.696 | 0.7010 |

### Heston Stochastic Vol (`v0=theta=0.04`, `kappa=2.0`, `xi=0.50`, `rho=-0.70`, `p0=2.2242`, wall time `67.27 s`)

| Cost c | Strategy | Mean PnL | Std PnL | CVaR-95 | Entropic Risk | Turnover | Mean Cost |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 0.000 | `unhedged` | -0.0250 | 2.9945 | 8.0646 | 3.8891 | 0.000 | 0.0000 |
| 0.000 | `bsm_delta` | -0.0224 | 0.5368 | 1.2865 | 0.0983 | 2.209 | 0.0000 |
| 0.000 | `leland_delta` | -0.0224 | 0.5368 | 1.2865 | 0.0983 | 2.209 | 0.0000 |
| 0.000 | `deep_cvar95` | -0.0212 | 0.5330 | 1.1482 | 0.0929 | 1.678 | 0.0000 |
| 0.000 | `deep_entropic` | -0.0226 | 0.5167 | 1.1962 | 0.0916 | 1.730 | 0.0000 |
| 0.002 | `unhedged` | -0.0250 | 2.9945 | 8.0646 | 3.8891 | 0.000 | 0.0000 |
| 0.002 | `bsm_delta` | -0.4643 | 0.5704 | 1.8399 | 0.5511 | 2.209 | 0.4419 |
| 0.002 | `leland_delta` | -0.4415 | 0.5592 | 1.7417 | 0.5235 | 2.099 | 0.4198 |
| 0.002 | `deep_cvar95` | -0.3255 | 0.5632 | 1.5122 | 0.4056 | 1.520 | 0.3044 |
| 0.002 | `deep_entropic` | -0.2532 | 0.6633 | 1.7235 | 0.3670 | 1.153 | 0.2307 |
| 0.005 | `unhedged` | -0.0250 | 2.9945 | 8.0646 | 3.8891 | 0.000 | 0.0000 |
| 0.005 | `bsm_delta` | -1.1271 | 0.6632 | 2.7514 | 1.2464 | 2.209 | 1.1047 |
| 0.005 | `leland_delta` | -1.0097 | 0.5976 | 2.3769 | 1.1030 | 1.977 | 0.9888 |
| 0.005 | `deep_cvar95` | -0.6812 | 0.6291 | 1.9878 | 0.7807 | 1.319 | 0.6600 |
| 0.005 | `deep_entropic` | -0.4558 | 0.8736 | 2.5303 | 0.6644 | 0.865 | 0.4325 |
| 0.010 | `unhedged` | -0.0250 | 2.9945 | 8.0646 | 3.8891 | 0.000 | 0.0000 |
| 0.010 | `bsm_delta` | -2.2318 | 0.8873 | 4.3684 | 2.4487 | 2.209 | 2.2093 |
| 0.010 | `leland_delta` | -1.8578 | 0.6647 | 3.3493 | 1.9726 | 1.837 | 1.8376 |
| 0.010 | `deep_cvar95` | -1.1880 | 0.7070 | 2.6612 | 1.3138 | 1.166 | 1.1674 |
| 0.010 | `deep_entropic` | -0.6910 | 1.1021 | 3.3171 | 1.0331 | 0.665 | 0.6656 |

### Headline Summary

- GBM Deep vs baselines (negative = lower risk): c=0.000: dCVaR(BSM)=-0.060, dCVaR(Lel)=-0.060, dEnt(BSM)=+0.017, turn=0.82x | c=0.002: dCVaR(BSM)=-0.276, dCVaR(Lel)=-0.118, dEnt(BSM)=-0.150, turn=0.76x | c=0.005: dCVaR(BSM)=-0.714, dCVaR(Lel)=-0.222, dEnt(BSM)=-0.558, turn=0.65x | c=0.010: dCVaR(BSM)=-1.621, dCVaR(Lel)=-0.428, dEnt(BSM)=-1.336, turn=0.59x
- Heston Deep vs baselines (negative = lower risk): c=0.000: dCVaR(BSM)=-0.138, dCVaR(Lel)=-0.138, dEnt(BSM)=-0.007, turn=0.76x | c=0.002: dCVaR(BSM)=-0.328, dCVaR(Lel)=-0.229, dEnt(BSM)=-0.184, turn=0.69x | c=0.005: dCVaR(BSM)=-0.764, dCVaR(Lel)=-0.389, dEnt(BSM)=-0.582, turn=0.60x | c=0.010: dCVaR(BSM)=-1.707, dCVaR(Lel)=-0.688, dEnt(BSM)=-1.416, turn=0.53x

## Key Observations

- **No-trade band adaptation:** As proportional cost rises from `0.000` to `0.010`, Deep Hedging cuts share turnover monotonically (`2.220` BSM → `1.303` CVaR / `0.696` entropic on GBM; `2.209` BSM → `1.166` CVaR / `0.665` entropic on Heston), outperforming both BSM delta and Leland volatility-adjusted delta on their respective risk objectives across all nonzero costs.
- **Honest frictionless boundary:** On frictionless GBM (`c = 0.000`), exact BSM delta is near-optimal for variance/entropic risk; with a modest CPU training budget (35 epochs, pure neural policy without a BSM anchor), `deep_entropic` trails BSM slightly (`0.0551` vs `0.0381`, `+0.017`). Even at `c = 0.000`, `deep_cvar95` reduces discrete-time tail risk (`0.7554` vs `0.8156`, `-0.060`).
- **Stochastic volatility advantage:** On Heston with strong leverage skew ($\rho = -0.70$), Deep Hedging beats BSM delta (even though BSM observes instantaneous $\sqrt{v_t}$) at every cost including `c = 0.000` (`CVaR-95`: `1.1482` vs `1.2865`; `Entropic`: `0.0916` vs `0.0983`), reflecting implicit learning of the skew-adjusted minimum-variance hedge.
- **Risk-measure tradeoff:** `deep_entropic` ($\lambda = 0.50$) trades less than `deep_cvar95` at high costs, accepting higher PnL std (`~1.10` vs `0.59–0.71` at `c = 0.010`) to cut mean transaction cost drag dramatically (`$0.67–$0.70` vs `$2.21–$2.22` for BSM).

## Limitations

- All results come from synthetic GBM and Heston simulations under zero interest rate, zero dividend yield, and a single short ATM European call liability; real markets feature jumps, bid-ask asymmetry, temporary/permanent price impact, discrete lot sizes, margin constraints, and unobservable instantaneous variance.
- Single-threaded CPU training (`n_train=4096`, `epochs=35`, `hidden_dim=24`) uses a modest budget; larger datasets and longer schedules would narrow the frictionless `c=0.000` GBM entropic gap against exact BSM delta.
- No variance-swap or second-option hedging instrument is included, so Heston vega risk remains partially unhedgeable by spot alone.
- Not financial or trading advice.
