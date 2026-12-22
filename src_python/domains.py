"""
Canonical Version-Free Domain Architecture Map for ArbitrageFree Quantitative Terminal.

Provides clean, semantic domain modules and entrypoints across all 20 institutional desks
while preserving full backward compatibility with historical module imports.
"""

from src_python import (
    alpha_engine as equity_alpha,
    altdata_portfolio_v11 as filings_and_stress,
    catalyst_pead_v15 as post_earnings_drift,
    cio_brain_v13 as executive_command,
    closed_loop_v19 as closed_loop_grader,
    derivatives_v10 as volatility_surfaces,
    dupire_and_scanner as neural_vol_scanner,
    earnings_intel_v18 as earnings_intelligence,
    econophysics_and_control as regime_physics,
    gex_and_payoff as dealer_gamma,
    hmm_conformal_deephedge as deep_hedging,
    institutional_feeds as market_feeds,
    institutional_ml_v8 as factor_ml,
    institutional_peak_v18 as horizon_and_forensics,
    intraday_0dte_v19 as intraday_0dte,
    lake_shadow_macro_v14 as signal_lake,
    microstructure_v9 as microstructure,
    oms_engine as equity_oms,
    options_oms_and_alerts_v17 as options_oms,
    portfolio_optimizer as market_neutral_optimizer,
    production_firewall_v12 as risk_firewall,
    scheduler_and_persistence_v16 as market_scheduler,
    season_earnings_backtest_v20 as season_backtester,
    sector_and_book_risk as sector_and_var,
    stat_arb as pairs_stat_arb,
    walkforward_alpha as walkforward_audit,
)

__all__ = [
    "closed_loop_grader",
    "dealer_gamma",
    "deep_hedging",
    "earnings_intelligence",
    "equity_alpha",
    "equity_oms",
    "executive_command",
    "factor_ml",
    "filings_and_stress",
    "horizon_and_forensics",
    "intraday_0dte",
    "market_feeds",
    "market_neutral_optimizer",
    "market_scheduler",
    "microstructure",
    "neural_vol_scanner",
    "options_oms",
    "pairs_stat_arb",
    "post_earnings_drift",
    "regime_physics",
    "risk_firewall",
    "season_backtester",
    "sector_and_var",
    "signal_lake",
    "volatility_surfaces",
    "walkforward_audit",
]
