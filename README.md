# Quantitative Finance & Market-Microstructure Lab

CPU-verifiable NumPy reference implementations, **68 passing CPU unit tests**, and leak-free synthetic backtesting benchmarks spanning optimal market making, Hawkes order flow, stochastic volatility, hierarchical portfolio allocation, and selection-bias diagnostics (CPCV, PBO, Deflated Sharpe Ratio).

> **Disclaimer:** Every dataset and simulation in this repository is **synthetic research data for educational and engineering evaluation only — not live market alpha claims, stock-market guarantees, or financial/trading advice**.

## Implemented Modules

| Module | Technique & Scope | Headline Result (`RESULTS.md`) |
|---|---|---|
| [`avellaneda_stoikov.py`](src/quant_finance_lab/avellaneda_stoikov.py) | Avellaneda-Stoikov (2008) reservation price & optimal spread MC | At `γ=0.10`: Sharpe `9.10` vs `4.77` symmetric fixed (`6.41` vs `1.90` under jump-diffusion toxicity) |
| [`hawkes_lob.py`](src/quant_finance_lab/hawkes_lob.py) | Univariate/bivariate Hawkes MLE (`O(N)`) + synthetic multi-level LOB | Branching ratio recovered `0.600` (true `0.600`), `ρ=0.613` (true `0.625`); OOS LOB AUC `0.678 → 0.557` (1–50 ev) |
| [`stochastic_vol.py`](src/quant_finance_lab/stochastic_vol.py) | BSM Greeks/IV, Heston QE MC, GARCH(1,1) QMLE & OOS forecast | Parity `0.000e+00`, Newton IV `2.776e-16`; Heston QE skew `+11.59%`; GARCH beats EWMA & constant var on OOS QLIKE/MSE |
| [`portfolio_cpcv.py`](src/quant_finance_lab/portfolio_cpcv.py) | Pure-NumPy HRP, Ledoit-Wolf MinVar, Purged K-Fold/CPCV, PBO/DSR | CPCV `0` violating pairs vs `80` naive; HRP Sharpe `+1.00` vs `1/N` `+0.68`; random-walk control `PBO=0.486` |

## Docs & Reproducibility

- [`RESULTS.md`](RESULTS.md) — Generated benchmark tables across all 4 modules.
- Research notes: [`avellaneda_stoikov`](docs/research/avellaneda_stoikov.md) · [`hawkes_lob`](docs/research/hawkes_lob.md) · [`stochastic_vol`](docs/research/stochastic_vol.md) · [`portfolio_cpcv`](docs/research/portfolio_cpcv.md).

```bash
pip install -e ".[dev]"
OMP_NUM_THREADS=1 pytest -q
PYTHONPATH=src OMP_NUM_THREADS=1 python -m benchmarks.run_all
```
