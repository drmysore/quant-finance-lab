# Quantitative Finance & Market-Microstructure Lab

CPU-verifiable NumPy and PyTorch reference implementations, **129 passing CPU unit tests**, and leak-free synthetic backtesting benchmarks spanning optimal market making, Hawkes order flow, stochastic volatility, hierarchical portfolio allocation, selection-bias diagnostics (CPCV/PBO/DSR), Kalman cointegration pairs trading, Deep Hedging under transaction costs, Gaussian HMM + Barra Euler risk attribution, and Almgren-Chriss optimal execution.

> **Disclaimer:** Every dataset and simulation in this repository is **synthetic research data for educational and engineering evaluation only — not live market alpha claims, stock-market guarantees, or financial/trading advice**.

## Implemented Modules (8)

| Module | Technique & Scope | Headline Result (`RESULTS.md`) |
|---|---|---|
| [`avellaneda_stoikov.py`](src/quant_finance_lab/avellaneda_stoikov.py) | Avellaneda-Stoikov (2008) reservation price & optimal spread MC | At `γ=0.10`: Sharpe `9.10` vs `4.77` symmetric fixed (`6.41` vs `1.90` under jump-diffusion toxicity) |
| [`hawkes_lob.py`](src/quant_finance_lab/hawkes_lob.py) | Univariate/bivariate Hawkes MLE (`O(N)`) + synthetic multi-level LOB | Branching ratio recovered `0.600` (true `0.600`), `ρ=0.613` (true `0.625`); OOS LOB AUC `0.678 → 0.557` (1–50 ev) |
| [`stochastic_vol.py`](src/quant_finance_lab/stochastic_vol.py) | BSM Greeks/IV, Heston QE MC, GARCH(1,1) QMLE & OOS forecast | Parity `0.000e+00`, Newton IV `2.776e-16`; Heston QE skew `+11.59%`; GARCH beats EWMA & constant var on OOS QLIKE/MSE |
| [`portfolio_cpcv.py`](src/quant_finance_lab/portfolio_cpcv.py) | Pure-NumPy HRP, Ledoit-Wolf MinVar, Purged K-Fold/CPCV, PBO/DSR | CPCV `0` violating pairs vs `80` naive; HRP Sharpe `+1.00` vs `1/N` `+0.68`; random-walk control `PBO=0.486` |
| [`cointegration_pairs.py`](src/quant_finance_lab/cointegration_pairs.py) | Engle-Granger ADF, OU half-life & online Kalman pairs backtest | Kalman hedge RMSE `0.0930` vs OLS `0.4357`; 20-seed Sharpe `+1.37` vs `+0.76`; RW control `-0.02` (`0/20` false pos) |
| [`deep_hedging.py`](src/quant_finance_lab/deep_hedging.py) | Buehler Deep Hedging (CVaR-95 & entropic) vs BSM & Leland | Wins CVaR-95 in `8/8` `(market, cost)` cells; Heston `c=0.010`: `dCVaR(BSM)=-1.707`, `turn=0.53×` |
| [`factor_risk_hmm.py`](src/quant_finance_lab/factor_risk_hmm.py) | Log-space Gaussian HMM (EM/Viterbi) + Barra Euler risk model | Viterbi `86.33%`, transition MAE `0.0043`, BIC selects `K=3` vs `K=1` control; Euler residual `0.00e+00` |
| [`optimal_execution.py`](src/quant_finance_lab/optimal_execution.py) | Almgren-Chriss (2000) optimal liquidation & sqrt-impact stress | Analytical vs MC max `|z|=0.37`, `Std[IS]` err `0.46%`; linear utility `$1.575M` vs TWAP `$2.068M` |

## Docs & Reproducibility

- [`RESULTS.md`](RESULTS.md) — Generated benchmark tables across all 8 modules.
- Research notes: [`avellaneda_stoikov`](docs/research/avellaneda_stoikov.md) · [`hawkes_lob`](docs/research/hawkes_lob.md) · [`stochastic_vol`](docs/research/stochastic_vol.md) · [`portfolio_cpcv`](docs/research/portfolio_cpcv.md) · [`cointegration_pairs`](docs/research/cointegration_pairs.md) · [`deep_hedging`](docs/research/deep_hedging.md) · [`factor_risk_hmm`](docs/research/factor_risk_hmm.md) · [`optimal_execution`](docs/research/optimal_execution.md).

```bash
pip install -e ".[dev]"
OMP_NUM_THREADS=1 pytest -q
PYTHONPATH=src OMP_NUM_THREADS=1 python -m benchmarks.run_all
```
