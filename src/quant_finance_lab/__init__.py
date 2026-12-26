"""Synthetic simulation & leak-free research lab: Avellaneda-Stoikov MM, Hawkes LOB, BSM/Heston/GARCH(1,1), HRP/CPCV/DSR/PBO, Kalman cointegration pairs, Deep Hedging, Gaussian HMM + Barra risk, and Almgren-Chriss optimal execution. Not financial advice."""

from quant_finance_lab import (
    avellaneda_stoikov,
    hawkes_lob,
    stochastic_vol,
    portfolio_cpcv,
    cointegration_pairs,
    deep_hedging,
    factor_risk_hmm,
    optimal_execution,
)

__all__ = [
    "avellaneda_stoikov",
    "hawkes_lob",
    "stochastic_vol",
    "portfolio_cpcv",
    "cointegration_pairs",
    "deep_hedging",
    "factor_risk_hmm",
    "optimal_execution",
]
