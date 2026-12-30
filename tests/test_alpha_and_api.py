import tempfile
from pathlib import Path

import quant_math
from src_python.alpha_engine import InstitutionalAlphaEngine
from src_python.dupire_and_scanner import calibrate_live_chain_and_scan
from src_python.historical_backtest import InstitutionalBacktester
from src_python.nlp_extractor import FinBERTAlphaExtractor
from src_python.oms_engine import InstitutionalOMSEngine
from src_python.portfolio_optimizer import optimize_institutional_portfolio
from src_python.walkforward_alpha import run_walkforward_alpha_backtest
from src_python.api_server import (
    health_check,
    compute_option_pricing,
    scan_alpha_signals,
    run_backtest,
    PricingRequest,
    AlphaScanRequest,
    BacktestRequest,
)


def test_cpp_american_pde_and_parallel_batch():
    engine = quant_math.AnalyticalPricingEngine()
    # American Put must be >= European Put (early exercise premium > 0 for positive rates)
    am = engine.american_option_pde(100.0, 100.0, 1.0, 0.05, 0.25, False, 0.0, 120, 120)
    assert am.price >= am.european_price - 1e-4
    assert am.early_exercise_premium > 0.05
    assert -1.0 <= am.delta <= 0.0

    # Parallel batch pricer matches single-call BS exactly
    n = 10000
    res = engine.parallel_batch_black_scholes([100.0] * n, [100.0] * n, [1.0] * n, [0.05] * n, [0.2] * n, True)
    assert len(res) == n
    assert abs(res[0] - 10.45058) < 1e-3


def test_alpha_engine_sl_pt_invariants():
    engine = InstitutionalAlphaEngine(prefer_live=False)
    report = engine.scan_universe(portfolio_capital=1_000_000.0, risk_per_trade_pct=1.0, include_news=True)
    assert report["summary"]["total_scanned"] == 12
    for sig in report["signals"]:
        assert 0.0 <= sig["conviction"] <= 100.0
        assert sig["risk_reward"] > 1.0
        assert -1.0 <= sig["sentiment_score"] <= 1.0
        if sig["side"] == "LONG":
            assert sig["stop_loss"] < sig["entry_price"] < sig["pt1"] < sig["pt2"]
        elif sig["side"] == "SHORT":
            assert sig["stop_loss"] > sig["entry_price"] > sig["pt1"] > sig["pt2"]


def test_dupire_local_vol_and_scanner():
    res = calibrate_live_chain_and_scan(symbol="SPY", epochs=50, prefer_live=False)
    assert res["total_contracts"] > 20
    assert len(res["dupire_surface"]["local_vol_pct"]) == 8
    assert res["pinn_rmse"] >= 0.0


def test_walkforward_alpha_and_ic():
    wf = run_walkforward_alpha_backtest(initial_capital=1_000_000.0, holding_horizon=10, prefer_live=False)
    assert wf["total_trades"] > 0
    assert "10d" in wf["alpha_decay"]
    assert len(wf["equity_curve"]) > 50


def test_ledoit_wolf_beta_neutral_optimizer():
    engine = InstitutionalAlphaEngine(prefer_live=False)
    signals = engine.scan_universe(include_news=False)["signals"]
    opt = optimize_institutional_portfolio(signals, mode="beta_neutral", prefer_live=False)
    assert 0.0 <= opt["ledoit_wolf_shrinkage"] <= 1.0
    assert abs(opt["portfolio_metrics"]["portfolio_beta_spy"]) < 0.05
    assert len(opt["correlation_matrix"]) == 12


def test_oms_risk_gate_and_kill_switch():
    with tempfile.TemporaryDirectory() as td:
        oms = InstitutionalOMSEngine(db_path=Path(td) / "test_oms.db", nav=1_000_000.0)
        # Valid order passes
        o1 = oms.submit_order("NVDA", "BUY", 100, 140.0, 140.0, 134.0, 150.0, 158.0)
        assert o1["status"] == "FILLED"
        # Fat-finger collar (>3.5% away from spot) rejected
        o2 = oms.submit_order("NVDA", "BUY", 100, 140.0, 160.0, 134.0, 150.0, 158.0)
        assert o2["status"] == "REJECTED"
        assert "Fat-finger" in o2["risk_note"]
        # Kill-switch halts all orders
        oms.toggle_kill_switch(True)
        o3 = oms.submit_order("AAPL", "BUY", 50, 230.0, 230.0, 224.0, 240.0, 248.0)
        assert o3["status"] == "REJECTED"
        assert "Kill-Switch" in o3["risk_note"]


def test_nlp_sentiment_extractor():
    nlp = FinBERTAlphaExtractor(prefer_live=False)
    bull = nlp.analyze_sentiment("NVDA beats earnings, surges on record AI growth and analyst upgrade")
    bear = nlp.analyze_sentiment("Company misses guidance, plunges amid antitrust probe and layoffs")
    assert bull["sentiment_score"] > 0.3
    assert bear["sentiment_score"] < -0.3


def test_backtester_and_fastapi_endpoints():
    bt = InstitutionalBacktester(initial_capital=1_000_000.0)
    res = bt.run_delta_hedged_backtest(n_days=90, seed=7)
    assert len(res["equity_curve"]) == 91
    assert res["es_99_daily"] >= res["var_99_daily"] - 1e-6

    h = health_check()
    assert h["status"] == "healthy"
    p = compute_option_pricing(PricingRequest(spot=100, strike=100, maturity=1.0, rate=0.05, sigma=0.2, is_call=False))
    assert p["american_price"] >= p["bs_price"] - 1e-3
    a = scan_alpha_signals(AlphaScanRequest(portfolio_capital=500000, risk_per_trade_pct=1.0, prefer_live=False, include_news=False))
    assert len(a["signals"]) == 12
    b = run_backtest(BacktestRequest(initial_capital=1000000, n_days=60))
    assert len(b["stress_scenarios"]) == 6


def test_env_config_provider_status():
    from src_python.env_config import provider_key_status
    status = provider_key_status()
    assert isinstance(status, dict)
    for k, v in status.items():
        assert isinstance(v, bool)


def test_dealer_gex_and_payoff_heatmap():
    from src_python.gex_and_payoff import compute_dealer_gex_and_skew, compute_strategy_payoff_heatmap
    gex = compute_dealer_gex_and_skew("SPY", prefer_live=False)
    assert gex["call_wall"] > 0
    assert gex["put_wall"] > 0
    assert len(gex["strike_profile"]) > 5

    hm = compute_strategy_payoff_heatmap(spot=100.0, iv=0.25, strategy="iron_condor")
    assert len(hm["pnl_matrix"]) == 9
    assert len(hm["pnl_matrix"][0]) == 13


def test_candlesticks_and_ridge_ml():
    from src_python.fundamentals_and_ml import get_candlestick_and_ridge_alpha
    res = get_candlestick_and_ridge_alpha("NVDA", prefer_live=False)
    assert len(res["candles"]) >= 60
    assert "predicted_5d_return_pct" in res["ridge_ml"]


def test_stat_arb_cointegration_and_ou_halflife():
    from src_python.stat_arb import analyze_cointegrated_pair
    p = analyze_cointegrated_pair("NVDA", "AMD", prefer_live=False)
    assert p["ou_half_life_days"] >= 1.0
    assert 0.05 <= p["hurst_exponent"] <= 0.95
    assert len(p["zscore_series"]) == 60


def test_sector_rotation_and_live_book_risk():
    from src_python.sector_and_book_risk import get_sector_rotation_heatmap, compute_live_book_risk
    sec = get_sector_rotation_heatmap(prefer_live=False)
    assert len(sec["sectors"]) == 12
    rk = compute_live_book_risk(prefer_live=False)
    assert rk["var_99_daily"] >= 0.0
    assert len(rk["stress_scenarios"]) == 6


def test_watchlists_and_alert_briefing():
    from src_python.watchlists_and_alerts import WatchlistAndAlertEngine
    with tempfile.TemporaryDirectory() as td:
        wl = WatchlistAndAlertEngine(db_path=Path(td) / "wl.db")
        res = wl.add_symbol("My Desk", "PLTR")
        assert "PLTR" in res["watchlists"]["My Desk"]
        res2 = wl.remove_symbol("My Desk", "PLTR")
        assert "PLTR" not in res2["watchlists"].get("My Desk", [])
        alert = wl.dispatch_alpha_briefing(webhook_url="", prefer_live=False, top_n=3)
        assert alert["ticket_count"] >= 1
        assert "ARBITRAGEFREE" in alert["briefing_text"]


def test_macro_regime_gate_and_5d_ensemble():
    from src_python.macro_regime_ensemble import evaluate_macro_regime_gate, run_macro_gated_5d_ensemble
    gate = evaluate_macro_regime_gate(prefer_live=False)
    assert 0.35 <= gate["exposure_multiplier"] <= 1.0
    ens = run_macro_gated_5d_ensemble(prefer_live=False)
    assert ens["holding_horizon_days"] == 5
    assert len(ens["equity_curve"]) > 10


def test_autopilot_safe_dry_run():
    from src_python.trade_journal_and_autopilot import AutopilotExecutionEngine
    ap = AutopilotExecutionEngine()
    assert ap.armed is False
    res = ap.run_cycle(dry_run=True, prefer_live=False)
    assert res["mode"] == "DRY_RUN_PREVIEW"


def test_rmt_almgren_tail_pdf_and_rough_bergomi():
    from src_python.econophysics_and_control import (
        compute_almgren_chriss_schedule,
        compute_breeden_litzenberger_tail_pdf,
        compute_rmt_marchenko_pastur_and_mst,
    )
    rmt = compute_rmt_marchenko_pastur_and_mst(prefer_live=False)
    assert rmt["lambda_plus"] > rmt["lambda_minus"]
    assert len(rmt["contagion_hubs"]) == 5

    ac = compute_almgren_chriss_schedule(total_shares=50000, spot=150.0)
    assert ac["ac_inventory"][0] == 50000
    assert ac["ac_inventory"][-1] == 0

    pdf = compute_breeden_litzenberger_tail_pdf(spot=100.0, maturity=0.25)
    assert pdf["rough_bergomi_atm_call"] > 2.0
    assert pdf["arbitrage_free"] is True


def test_hmm_conformal_and_deep_hedging():
    from src_python.hmm_conformal_deephedge import (
        compute_conformal_sl_pt,
        fit_3state_gaussian_hmm,
        run_deep_hedging_cvar_benchmark,
    )
    hmm = fit_3state_gaussian_hmm("SPY", prefer_live=False)
    assert abs(sum(hmm["posterior_probs_pct"].values()) - 100.0) < 0.5

    conf = compute_conformal_sl_pt("NVDA", prefer_live=False)
    assert conf["conformal_95_low"] <= conf["conformal_90_low"] < conf["conformal_90_high"] <= conf["conformal_95_high"]

    dh = run_deep_hedging_cvar_benchmark(epochs=25)
    assert dh["deep_hedge_cvar_95"] > 0.0
    assert dh["bs_cvar_95"] > 0.0


def test_v8_meta_labeling_cpcv_and_7factor_neutralizer():
    from src_python.institutional_ml_v8 import (
        compute_cross_sectional_7factor_neutralizer,
        compute_triple_barrier_meta_labeling,
        run_cpcv_dsr_pbo,
    )
    ml = compute_triple_barrier_meta_labeling("SPY", prefer_live=False)
    assert 0.0 <= ml["meta_win_probability_pct"] <= 100.0
    assert 0.0 <= ml["recommended_bet_size_pct"] <= 100.0
    assert 0.1 <= ml["ffd"]["optimal_d"] <= 1.0
    assert ml["dollar_bars"]["n_dollar_bars"] >= 5

    cpcv = run_cpcv_dsr_pbo("SPY", prefer_live=False)
    assert cpcv["cpcv_splits"] == 15
    assert 0.0 <= cpcv["pbo_overfit_prob_pct"] <= 100.0
    assert 0.0 <= cpcv["deflated_sharpe_prob_pct"] <= 100.0

    fac = compute_cross_sectional_7factor_neutralizer(prefer_live=False)
    assert fac["n_universe"] == 12
    assert fac["beta_neutralized"] is True
    assert fac["top_long"] != fac["top_short"]


def test_v9_microstructure_hawkes_vpin_and_tca():
    import quant_math
    from src_python.microstructure_v9 import (
        compute_avellaneda_stoikov_and_propagator,
        compute_live_tca_tearsheet,
        compute_vpin_kyle_and_hawkes,
    )
    cpp = quant_math.AnalyticalPricingEngine()
    hk = cpp.fit_hawkes_exponential([0.0, 0.1, 0.12, 0.15, 0.19, 1.5, 1.52, 1.55, 1.58, 3.0, 3.03, 3.05, 3.08])
    assert 0.0 < hk.branching_ratio < 1.0
    assert hk.mu > 0.0 and hk.beta > 0.0

    vh = compute_vpin_kyle_and_hawkes("SPY", prefer_live=False)
    assert 0.0 <= vh["vpin"] <= 1.0
    assert vh["circuit_breaker"] in {"SAFE_LIQUIDITY", "ELEVATED_TOXICITY", "HALT_ENTRIES_CRITICAL"}
    assert 0.0 < vh["hawkes"]["branching_ratio"] < 1.0

    as_res = compute_avellaneda_stoikov_and_propagator(spot=150.0, daily_vol=0.022)
    assert as_res["optimal_spread_dollars"] > 0.0
    assert len(as_res["quote_ladder"]) == 7
    assert as_res["propagator"]["impact_bps"][0] > as_res["propagator"]["impact_bps"][-1]

    tca = compute_live_tca_tearsheet()
    assert tca["execution_grade"] in {"A+", "A", "B", "C"}


def test_v10_essvi_bates_yield_curve_signatures_and_dispersion():
    import quant_math
    from src_python.derivatives_v10 import (
        compute_bootstrapped_yield_curve,
        compute_essvi_and_bates_svj,
        compute_path_signature_lead_lag,
        compute_variance_swap_and_dispersion,
    )
    cpp = quant_math.AnalyticalPricingEngine()
    iv_atm = cpp.essvi_implied_vol(0.0, 0.25, 0.01, -0.65, 1.2, 0.5)
    assert abs(iv_atm - 0.20) < 1e-4
    bates = cpp.cos_bates_svj_call(100.0, 100.0, 0.25, 0.045)
    assert bates > 3.5

    ev = compute_essvi_and_bates_svj("SPY", prefer_live=False)
    assert ev["static_arbitrage_free"] is True
    assert ev["calendar_violations"] == 0 and ev["butterfly_violations"] == 0

    yc = compute_bootstrapped_yield_curve()
    assert len(yc["zero_curve_pct"]) == 9
    assert yc["discrete_div_pde_demo"]["dividend_put_lift"] > 0.0

    sig = compute_path_signature_lead_lag(prefer_live=False)
    assert len(sig["top_lead_lag_pairs"]) == 6

    disp = compute_variance_swap_and_dispersion(prefer_live=False)
    assert disp["fair_var_swap_strike_pct"] > 5.0
    assert 0.05 <= disp["implied_correlation"] <= 0.98


def test_v11_altdata_hrp_bl_and_crisis_replay():
    from src_python.altdata_portfolio_v11 import (
        analyze_sec_altdata_and_uoa,
        compute_hrp_and_black_litterman,
        run_historical_crisis_replay,
    )
    alt = analyze_sec_altdata_and_uoa("NVDA", prefer_live=False)
    assert -1.0 <= alt["loughran_mcdonald_nlp"]["net_sentiment"] <= 1.0
    assert alt["unusual_options"]["put_call_vol_ratio"] > 0.0

    hrp = compute_hrp_and_black_litterman(prefer_live=False)
    assert hrp["n_assets"] == 12
    assert abs(sum(a["hrp_weight_pct"] for a in hrp["allocations"]) - 100.0) < 0.2
    assert abs(sum(a["bl_weight_pct"] for a in hrp["allocations"]) - 100.0) < 0.2

    cr = run_historical_crisis_replay(portfolio_value=1_000_000.0, prefer_live=False)
    assert len(cr["scenarios"]) == 6
    assert cr["worst_hrp_pnl_usd"] < 0.0


def test_v12_firewall_drift_strategy_builder_and_tearsheet():
    from src_python.production_firewall_v12 import (
        PreTradeRiskFirewall,
        compute_model_drift_monitor,
        evaluate_multileg_strategy,
        generate_institutional_tearsheet_html,
    )
    fw = PreTradeRiskFirewall(max_order_notional=100_000.0, price_collar_pct=3.0)
    ok = fw.validate_order("SPY", "BUY", 100, 500.0, 500.0, nav=1_000_000.0)
    assert ok["decision"] == "APPROVED"
    fat = fw.validate_order("SPY", "BUY", 100, 550.0, 500.0, nav=1_000_000.0)
    assert fat["decision"] == "REJECTED"
    assert "FAT_FINGER_COLLAR" in fat["failed_rules"]

    dr = compute_model_drift_monitor("SPY", prefer_live=False)
    assert dr["max_psi"] >= 0.0
    assert dr["canary_gate"] in {"LIVE_PROMOTED", "SHADOW_WATCH", "RETRAIN_REQUIRED"}

    st = evaluate_multileg_strategy("SPY", preset="IRON_CONDOR", spot=500.0, iv=0.22, days_to_exp=30)
    assert len(st["legs"]) == 4
    assert 0.5 <= st["prob_of_profit_pct"] <= 99.5
    assert st["max_profit_usd"] > 0.0

    memo = generate_institutional_tearsheet_html("SPY", prefer_live=False)
    assert "Institutional Quantitative Research Memorandum" in memo and "SPY" in memo


def test_v13_cio_brain_and_friction_backtest():
    from src_python.cio_brain_v13 import (
        compute_cio_unified_conviction,
        run_friction_event_backtest,
    )
    t = compute_cio_unified_conviction("SPY", capital=1_000_000.0, prefer_live=False)
    assert -100.0 <= t["unified_conviction_score"] <= 100.0
    assert t["gates_total"] == 6 and 0 <= t["gates_passed"] <= 6
    assert t["reward_risk_ratio"] > 0.5

    bt = run_friction_event_backtest("SPY", initial_capital=1_000_000.0, prefer_live=False)
    assert len(bt["net_equity"]) > 20
    assert bt["total_friction_usd"] >= 0.0


def test_v14_signal_lake_shadow_ab_and_macro_parity(tmp_path):
    from src_python.lake_shadow_macro_v14 import (
        SignalLakeStore,
        compute_cross_asset_macro_parity,
        compute_shadow_ab_leaderboard,
    )
    lake = SignalLakeStore(db_path=str(tmp_path / "test_lake.db"))
    rec = lake.record_snapshot("SPY", 500.0, "BUY", 42.5, 63.0, 5)
    assert rec["recorded"] is True
    assert len(lake.list_recent(5)) == 1

    sb = compute_shadow_ab_leaderboard(prefer_live=False)
    assert len(sb["leaderboard"]) == 4
    assert sb["leaderboard"][0]["status"] == "CHAMPION_PROMOTED"

    mp = compute_cross_asset_macro_parity(target_vol_pct=10.0, prefer_live=False)
    assert len(mp["sleeves"]) == 7
    assert mp["vol_scaler"] > 0.0


def test_v15_earnings_pead_and_iv_crush():
    from src_python.catalyst_pead_v15 import (
        analyze_earnings_pead_and_iv_crush,
        scan_pead_and_iv_crush_universe,
    )
    res = analyze_earnings_pead_and_iv_crush("NVDA", prefer_live=False)
    assert res["pead_signal"] in {"BULLISH_PEAD_DRIFT", "BEARISH_PEAD_DRIFT", "NEUTRAL_PEAD"}
    assert res["iv_crush_trade"] in {"SELL_IV_CRUSH_CONDOR", "BUY_GAMMA_STRADDLE", "FAIR_EVENT_PRICING"}

    scan = scan_pead_and_iv_crush_universe(prefer_live=False)
    assert scan["n_scanned"] == 6


def test_v16_earnings_1dte_scheduler_and_api_routes():
    from src_python.earnings_1dte_engine_v16 import (
        get_upcoming_earnings_calendar,
        predict_post_earnings_and_1dte_otm,
    )
    from src_python.scheduler_and_persistence_v16 import SCHEDULER_V16
    import src_python.api_server as srv

    cal = get_upcoming_earnings_calendar(days_ahead=7, prefer_live=False)
    assert len(cal["events"]) >= 3
    assert cal["t_minus_1_count"] >= 1

    pred = predict_post_earnings_and_1dte_otm("NVDA", capital=100_000.0, risk_pct=1.0, prefer_live=False)
    assert pred["predicted_post_earnings_price"] > 0.0
    assert 50.0 <= pred["calibrated_dir_prob_pct"] <= 75.0
    assert len(pred["ten_factor_scorecard"]) == 10
    assert isinstance(pred["play_callout"], str) and len(pred["play_callout"]) > 5
    assert pred["trade_1dte_otm"]["entry_premium"] > 0.0
    assert pred["iv_crush_protected_spread"]["net_debit"] > 0.0

    cycle = SCHEDULER_V16.run_scheduled_cycle(prefer_live=False)
    assert cycle["snapshots_recorded"] >= 1
    ic = SCHEDULER_V16.compute_realized_forward_ic(prefer_live=False)
    assert ic["n_graded"] >= 1

    # Verify all 18 desks' routes are registered on FastAPI app
    paths = {r.path for r in srv.app.routes}
    for required in (
        "/api/health",
        "/api/frontier/rmt",
        "/api/ml/v8/meta-label/{symbol}",
        "/api/microstructure/v9/vpin-hawkes/{symbol}",
        "/api/derivatives/v10/essvi-bates/{symbol}",
        "/api/altdata/v11/hrp-bl",
        "/api/v12/tearsheet/{symbol}",
        "/api/v13/cio-conviction/{symbol}",
        "/api/v14/shadow-leaderboard",
        "/api/v15/pead-scan",
        "/api/v16/earnings/predict/{symbol}",
        "/api/v17/options/order",
        "/api/v17/earnings/dispatch-alert",
    ):
        assert required in paths, f"Missing route: {required}"


def test_v17_options_oms_and_t1_earnings_alert(tmp_path):
    from src_python.options_oms_and_alerts_v17 import (
        OptionsPaperOMS,
        build_occ_symbol,
        dispatch_t1_earnings_alert,
    )
    from src_python.production_firewall_v12 import FIREWALL_V12

    FIREWALL_V12.kill_switch_tripped = False
    occ = build_occ_symbol("MU", "CALL", 855.0)
    assert occ.startswith("MU") and "C00855000" in occ

    oms = OptionsPaperOMS(db_path=str(tmp_path / "test_opt.db"))
    o = oms.submit_options_order("MU", "CALL", 855.0, 1, 2.31, structure="1DTE_OTM_SPREAD", route_to_alpaca=False)
    assert o["status"] == "PAPER_FILLED"
    assert len(oms.get_blotter(5)) == 1

    alert = dispatch_t1_earnings_alert(webhook_url="", prefer_live=False, top_n=2)
    assert len(alert["picks"]) >= 1
    assert "T-1 Earnings Play Callout" in alert["briefing_text"]


def test_v18_earnings_15pillar_guidance_supply_chain_and_priced_in():
    from src_python.earnings_intel_v18 import (
        predict_post_earnings_and_1dte_otm,
        scan_t1_earnings_universe_v18,
    )

    p = predict_post_earnings_and_1dte_otm("NVDA", capital=100_000.0, risk_pct=1.0, prefer_live=False)
    assert p["engine_version"] == "v18.0_15PILLAR_GUIDANCE_ML"
    assert len(p["fifteen_pillar_scorecard"]) == 15
    assert len(p["ten_factor_scorecard"]) == 10
    assert 50.0 <= p["calibrated_dir_prob_pct"] <= 75.0

    gp = p["guidance_projection"]
    assert gp["projected_guidance_call"] in {
        "BEAT_AND_RAISE_PROJECTED",
        "IN_LINE_REAFFIRM_PROJECTED",
        "CAUTIOUS_CONSERVATIVE_GUIDE",
        "GUIDANCE_CUT_OR_MISS_WARNING",
    }
    assert 10.0 <= gp["guidance_raise_prob_pct"] <= 90.0

    sc = p["supply_chain_and_demand"]
    assert sc["supply_chain_status"] in {
        "LEAN_CHANNEL_TIGHT_SUPPLY",
        "INVENTORY_GLUT_WARNING",
        "BALANCED_INVENTORY_CHANNEL",
    }
    assert len(sc["peer_readthrough"]["peers_evaluated"]) >= 1

    pi = p["priced_in_detector"]
    assert 0.0 <= pi["priced_in_score_100"] <= 100.0
    assert pi["verdict"] in {
        "PRICED_FOR_PERFECTION_TRAP",
        "UNDER_PRICED_COILED_SPRING",
        "BEARISH_CAPITULATED_LOW_BAR",
        "OVER_HEDGED_SQUEEZE_SETUP",
        "FAIR_EXPECTATIONS_BAR",
    }

    wf = p["walkforward_earnings_backtest"]
    assert wf["n_quarters_evaluated"] >= 4
    assert len(wf["historical_ledger"]) >= 4

    qd = p["quantile_move_distribution_pct"]
    assert qd["q10"] <= qd["q25"] <= qd["q50_median"] <= qd["q75"] <= qd["q90"]

    scan = scan_t1_earnings_universe_v18(symbols=["NVDA", "MSFT", "AAPL"], prefer_live=False)
    assert scan["n_scanned"] == 3


def test_v18_kalman_stacking_forensics_kelly_and_routes():
    from src_python.institutional_peak_v18 import (
        audit_platform_live_provenance,
        compute_dynamic_kelly_cvar_allocator,
        compute_forensic_accounting_and_quality,
        compute_kalman_stacking_forecast,
    )
    import src_python.api_server as srv

    st = compute_kalman_stacking_forecast("NVDA", prefer_live=False)
    assert st["kalman_state"]["filtered_fair_price"] > 0.0
    assert 0.20 <= st["regime_physics"]["hurst_exponent"] <= 0.80
    assert abs(sum(st["stacking_ensemble"]["weights"].values()) - 1.0) < 0.02
    assert len(st["multi_horizon_fan"]) == 4
    for h in st["multi_horizon_fan"]:
        assert h["q10_price"] <= h["q25_price"] <= h["q50_median_price"] <= h["q75_price"] <= h["q90_price"]

    fo = compute_forensic_accounting_and_quality("NVDA", prefer_live=False)
    assert 0 <= fo["piotroski_f_score_9"] <= 9
    assert fo["altman_zone"] in {"SAFE_FORTRESS_ZONE", "GREY_WATCH_ZONE", "DISTRESS_DEFAULT_WARNING"}

    kc = compute_dynamic_kelly_cvar_allocator(capital=1_000_000.0, kelly_fraction=0.35, prefer_live=False)
    assert len(kc["allocations"]) == 8
    assert kc["gross_exposure_pct"] > 0.0

    aud = audit_platform_live_provenance(prefer_live=False)
    assert aud["platform_version"] == "v25.0.0"
    assert aud["cpp17_kernel_online"] is True
    assert aud["total_execution_desks"] == 21
    assert aud["expanded_universe_size"] == 40
    assert aud["emerging_discovery_pool_size"] == 32
    assert "charm" in aud["cpp17_higher_order_greeks"]

    paths = {r.path for r in srv.app.routes}
    for req_path in (
        "/api/v18/earnings/intel/{symbol}",
        "/api/v18/earnings/scan",
        "/api/v18/meta-alpha/forecast/{symbol}",
        "/api/v18/forensic/quality/{symbol}",
        "/api/v18/portfolio/kelly-cvar",
        "/api/v18/system/audit",
    ):
        assert req_path in paths, f"Missing v18 route: {req_path}"


def test_v19_closed_loop_grader_bayesian_weights_and_multileg_oms(tmp_path):
    from src_python.closed_loop_v19 import ClosedLoopEarningsGrader
    from src_python.earnings_intel_v18 import predict_post_earnings_and_1dte_otm
    from src_python.options_oms_and_alerts_v17 import OptionsPaperOMS
    from src_python.production_firewall_v12 import FIREWALL_V12

    FIREWALL_V12.kill_switch_tripped = False
    oms = OptionsPaperOMS(db_path=str(tmp_path / "mleg_opt.db"))

    # Atomic 2-leg Debit Spread
    debit_ticket = oms.submit_multileg_options_order(
        underlying="MU",
        structure="1DTE_DEBIT_SPREAD",
        legs=[
            {"side": "BUY", "option_type": "CALL", "strike": 100.0, "ratio": 1, "entry_price": 3.40},
            {"side": "SELL", "option_type": "CALL", "strike": 105.0, "ratio": 1, "entry_price": 1.35},
        ],
        contracts=2,
        net_limit_price=2.05,
        net_type="DEBIT",
        route_to_alpaca=False,
    )
    assert debit_ticket["status"] == "PAPER_FILLED"
    assert debit_ticket["max_loss_usd"] == 410.0
    assert debit_ticket["max_profit_usd"] == 590.0

    # Atomic 4-leg Iron Condor
    ic_ticket = oms.submit_multileg_options_order(
        underlying="SPY",
        structure="0DTE_IRON_CONDOR",
        legs=[
            {"side": "BUY", "option_type": "PUT", "strike": 570.0, "ratio": 1, "entry_price": 0.40},
            {"side": "SELL", "option_type": "PUT", "strike": 575.0, "ratio": 1, "entry_price": 1.15},
            {"side": "SELL", "option_type": "CALL", "strike": 590.0, "ratio": 1, "entry_price": 1.10},
            {"side": "BUY", "option_type": "CALL", "strike": 595.0, "ratio": 1, "entry_price": 0.35},
        ],
        contracts=1,
        net_limit_price=1.50,
        net_type="CREDIT",
        route_to_alpaca=False,
    )
    assert ic_ticket["status"] == "PAPER_FILLED"
    assert ic_ticket["max_loss_usd"] == 350.0
    assert ic_ticket["max_profit_usd"] == 150.0

    mtm = oms.mark_blotter_to_market(limit=10, prefer_live=False)
    assert mtm["open_tickets"] == 2
    assert len(mtm["orders"]) == 2

    # Closed-Loop T-1 -> T+1 Auto-Grader & Empirical Bayes Pillar Weights
    grader = ClosedLoopEarningsGrader(db_path=str(tmp_path / "closed_loop.db"))
    pred = predict_post_earnings_and_1dte_otm("NVDA", prefer_live=False)
    rec = grader.record_t1_prediction(pred, report_date="2026-11-20")
    assert rec["status"] == "PENDING_PRINT"

    post_px = float(pred["spot"]) * (1.045 if pred["predicted_move_pct"] >= 0 else 0.955)
    g_res = grader.grade_single_prediction("NVDA", "2026-11-20", post_open_price=post_px, pre_close_price=float(pred["spot"]))
    assert g_res is not None
    assert g_res["direction_hit"] is True
    assert 0.0 <= g_res["brier_score"] <= 1.0

    dash = grader.run_t_plus_1_auto_grader(prefer_live=False)
    assert dash["n_graded"] >= 4
    weights = grader.get_pillar_weights_array()
    assert len(weights) == 15
    assert all(0.60 <= w <= 1.45 for w in weights)


def test_v19_intraday_0dte_charm_vanna_and_cpp17_greeks():
    import quant_math
    from src_python.intraday_0dte_v19 import analyze_intraday_0dte_and_dealer_flows

    cpp = quant_math.AnalyticalPricingEngine()
    S, K, T, r, sig = 500.0, 505.0, 4.0 / 365.0, 0.045, 0.22
    g = cpp.black_scholes_greeks(S, K, T, r, sig, True)

    # Finite-difference verification of C++17 Charm (-dDelta/dT) & Speed (dGamma/dS)
    dT = 1e-5
    g_dt = cpp.black_scholes_greeks(S, K, T - dT, r, sig, True)
    fd_charm = (g_dt.delta - g.delta) / dT
    assert abs(g.charm - fd_charm) < 5e-2
    assert abs(g.vomma - g.volga) < 1e-12

    dS = 0.05
    g_up = cpp.black_scholes_greeks(S + dS, K, T, r, sig, True)
    g_dn = cpp.black_scholes_greeks(S - dS, K, T, r, sig, True)
    fd_speed = (g_up.gamma - g_dn.gamma) / (2.0 * dS)
    assert abs(g.speed - fd_speed) < 1e-5

    d0 = analyze_intraday_0dte_and_dealer_flows("SPY", capital=100_000.0, risk_pct=0.5, hours_to_close=3.0, prefer_live=False)
    assert d0["engine_version"] == "v20.0_CPP17_CHARM_VANNA_0DTE"
    assert d0["expected_move_cone"]["lower_band_price"] < d0["spot"] < d0["expected_move_cone"]["upper_band_price"]
    assert len(d0["strike_profile"]) >= 7
    assert d0["trade_ticket"]["recommended_structure"] in {
        "NONE_SKIP",
        "0DTE_IRON_CONDOR",
        "0DTE_BULL_CALL_DEBIT_SPREAD",
        "0DTE_BULL_PUT_CREDIT_SPREAD",
        "0DTE_BEAR_PUT_DEBIT_SPREAD",
        "0DTE_BEAR_CALL_CREDIT_SPREAD",
    }


def test_v20_season_earnings_backtester_and_admin_auth_gate(monkeypatch):
    from fastapi import HTTPException
    import pytest
    import src_python.api_server as srv
    from src_python.season_earnings_backtest_v20 import run_season_wide_earnings_backtest_v20

    bt = run_season_wide_earnings_backtest_v20(
        symbols=["NVDA", "MU", "AAPL", "MSFT", "META", "AMZN", "AMD", "AVGO"],
        starting_capital=100_000.0,
        risk_pct_per_trade=1.0,
        prefer_live=False,
    )
    assert bt["universe_count"] == 8
    assert bt["total_events_evaluated"] >= 20
    assert len(bt["priced_in_bucket_attribution"]) == 3
    assert len(bt["ticker_leaderboard"]) == 8
    assert bt["portfolio_metrics"]["ending_capital_usd"] > 0.0

    # Verify ADMIN_API_TOKEN production auth gate: open when unset, strict 401 when set
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
    assert srv.require_admin_token(x_admin_token="", authorization="") is True

    monkeypatch.setenv("ADMIN_API_TOKEN", "institutional-secret-2026")
    with pytest.raises(HTTPException) as exc_missing:
        srv.require_admin_token(x_admin_token="", authorization="")
    assert exc_missing.value.status_code == 401

    with pytest.raises(HTTPException) as exc_wrong:
        srv.require_admin_token(x_admin_token="wrong-token", authorization="")
    assert exc_wrong.value.status_code == 401

    assert srv.require_admin_token(x_admin_token="institutional-secret-2026", authorization="") is True
    assert srv.require_admin_token(x_admin_token="", authorization="Bearer institutional-secret-2026") is True

    from src_python import domains
    assert hasattr(domains.earnings_intelligence, "predict_post_earnings_and_1dte_otm")
    assert hasattr(domains.intraday_0dte, "analyze_intraday_0dte_and_dealer_flows")
    assert hasattr(domains.season_backtester, "run_season_wide_earnings_backtest_v20")

    paths = {r.path for r in srv.app.routes}
    for req_path in (
        "/api/v19/options/multileg-order",
        "/api/v19/options/blotter-mtm",
        "/api/v19/earnings/record-t1",
        "/api/v19/earnings/grader/status",
        "/api/v19/earnings/grader/run-now",
        "/api/v19/earnings/pillar-weights",
        "/api/v19/zerodte/{symbol}",
        "/api/v20/earnings/season-backtest",
        "/api/v20/auth/status",
        "/api/executive/conviction/{symbol}",
        "/api/tearsheet/{symbol}",
        "/api/earnings/intel/{symbol}",
        "/api/earnings/season-backtest",
        "/api/forecast/horizon/{symbol}",
        "/api/forensics/quality/{symbol}",
        "/api/zerodte/{symbol}",
        "/api/options/multileg-order",
        "/api/system/audit",
        "/api/auth/status",
    ):
        assert req_path in paths, f"Missing route: {req_path}"


def test_high_potential_universe_top5_signal_vault_8k_and_auto_exit(tmp_path):
    import src_python.api_server as srv
    from src_python import domains
    from src_python.options_oms_and_alerts_v17 import OptionsPaperOMS
    from src_python.production_firewall_v12 import FIREWALL_V12
    from src_python.signal_vault import (
        SignalVaultStore,
        compute_top5_best_of_best_signals,
        scan_live_sec_8k_and_pead_catalysts,
    )

    FIREWALL_V12.kill_switch_tripped = False

    # 1. Expanded High-Potential Growth & Mid-Cap Universe (40 total, 28 high-potential only)
    engine = InstitutionalAlphaEngine(prefer_live=False)
    full_scan = engine.scan_universe(include_news=False, universe_mode="all_potential")
    assert full_scan["summary"]["total_scanned"] == 40
    assert full_scan["summary"]["high_potential_count"] == 28

    hp_scan = engine.scan_universe(include_news=False, universe_mode="high_potential_only")
    assert hp_scan["summary"]["total_scanned"] == 28
    assert all(s["tier"] == "HIGH_POTENTIAL" for s in hp_scan["signals"])
    for sig in hp_scan["signals"]:
        op = sig["suggested_option"]
        assert op["option_type"] in ("CALL", "PUT")
        assert len(op["expiry_date"]) == 10
        assert op["dte_days"] >= 7
        assert op["entry_premium"] > 0.0
        if op["option_type"] == "CALL":
            assert op["strike"] > sig["spot"]
        else:
            assert op["strike"] < sig["spot"]

    # 2. Persistent SignalVaultStore + MTM refresh
    vault = SignalVaultStore(db_path=str(tmp_path / "vault_test.db"))
    saved = vault.record_signal({
        "symbol": "PLTR",
        "option_type": "CALL",
        "otm_strike": 80.0,
        "expiry_date": "2027-01-22",
        "dte_days": 21,
        "option_entry_premium": 2.40,
        "spot_at_signal": 76.40,
        "conviction_score": 84.5,
        "win_prob_pct": 65.0,
        "source_desk": "TOP_5_BEST",
    })
    assert saved["symbol"] == "PLTR"
    assert saved["otm_strike"] == 80.0
    listed = vault.list_signals(source_desk="TOP_5_BEST", refresh_mtm=True, prefer_live=False)
    assert listed["summary"]["total_signals"] == 1
    assert listed["signals"][0]["latest_option_mark"] > 0.0

    # 3. Top 5 Best-of-Best Cross-Validated OTM Options Selector
    top5 = compute_top5_best_of_best_signals(
        capital=100_000.0,
        risk_pct=1.0,
        universe_mode="all_potential",
        prefer_live=False,
    )
    assert top5["total_universe_scanned"] == 40
    assert len(top5["top5_signals"]) == 5
    ranks = [p["rank"] for p in top5["top5_signals"]]
    assert ranks == [1, 2, 3, 4, 5]
    for pick in top5["top5_signals"]:
        assert pick["tier"] != "ETF"
        op = pick["option_play"]
        assert op["option_type"] in ("CALL", "PUT")
        assert len(op["expiry_date"]) == 10
        assert len(op["occ_symbol"]) >= 16
        assert op["entry_premium"] > 0.0
        assert op["expected_value_roi_pct"] > 0.0
        if op["option_type"] == "CALL":
            assert op["strike"] > pick["spot"]
        else:
            assert op["strike"] < pick["spot"]

    # 4. Live SEC 8-K Item 2.02 & PEAD Catalyst Streamer
    cat = scan_live_sec_8k_and_pead_catalysts(limit=6, prefer_live=False)
    assert cat["catalysts_found"] == 6
    assert all(c["option_play"]["option_type"] in ("CALL", "PUT") for c in cat["catalysts"])

    # 5. Automated T+1 09:40 ET Paper/Broker Exit Manager
    oms = OptionsPaperOMS(db_path=str(tmp_path / "auto_exit_opt.db"))
    t1_ord = oms.submit_options_order(
        underlying="PLTR",
        option_type="CALL",
        strike=80.0,
        contracts=2,
        limit_price=2.10,
        structure="1DTE_OTM_SINGLE",
        expiry_date="2027-01-15",
        route_to_alpaca=False,
    )
    assert t1_ord["status"] == "PAPER_FILLED"
    exit_res = oms.close_due_and_t1_positions(force_close_event_plays=True, prefer_live=False)
    assert exit_res["closed_this_cycle_count"] == 1
    closed_ledger = oms.get_closed_positions_ledger()
    assert closed_ledger["summary"]["total_closed_tickets"] == 1
    assert closed_ledger["closed_orders"][0]["status"] == "CLOSED_AUTO_EXIT"

    # 6. Domains & New Clean Routes
    assert hasattr(domains.signal_vault, "compute_top5_best_of_best_signals")
    paths = {r.path for r in srv.app.routes}
    for req_path in (
        "/api/signals/top5",
        "/api/signals/vault",
        "/api/signals/vault/record",
        "/api/catalysts/sec-8k-live",
        "/api/options/auto-exit/run",
        "/api/options/closed-ledger",
        "/api/options/order",
    ):
        assert req_path in paths, f"Missing new route: {req_path}"


def test_dynamic_discovery_vault_attribution_csv_book_greeks_roll_and_0950_alert(tmp_path):
    import csv
    import io
    import src_python.api_server as srv
    from src_python import domains
    from src_python.market_discovery import discover_dynamic_market_breakouts_and_upgrades
    from src_python.options_oms_and_alerts_v17 import OptionsPaperOMS
    from src_python.production_firewall_v12 import FIREWALL_V12
    from src_python.signal_vault import (
        SignalVaultStore,
        dispatch_morning_top5_options_alert,
    )

    FIREWALL_V12.kill_switch_tripped = False

    # 1. Dynamic Market-Wide Breakout & Analyst Upgrade Discovery + 32-Stock Emerging Pool
    disc = discover_dynamic_market_breakouts_and_upgrades(
        limit=8,
        capital=100_000.0,
        risk_pct=1.0,
        prefer_live=False,
        log_to_vault=False,
    )
    assert disc["candidates_inspected"] >= 32
    assert disc["discoveries_returned"] == 8
    for item in disc["discoveries"]:
        assert item["tier"] == "HIGH_POTENTIAL"
        assert 48.0 <= item["discovery_score"] <= 97.0
        assert "verdict" in item["analyst_ratings"]
        op = item["suggested_option"]
        assert op["option_type"] in ("CALL", "PUT")
        assert len(op["expiry_date"]) == 10
        assert op["entry_premium"] > 0.0

    engine = InstitutionalAlphaEngine(prefer_live=False)
    dyn_scan = engine.scan_universe(include_news=False, universe_mode="dynamic_discovery")
    assert dyn_scan["summary"]["total_scanned"] == 32

    # 2. Signal Vault Performance Attribution, Adaptive Empirical Bayes Multipliers & CSV Export
    vault = SignalVaultStore(db_path=str(tmp_path / "vault_attrib.db"))
    vault.record_batch([
        {
            "signal_date": "2026-12-10",
            "symbol": "PLTR",
            "theme": "ai_software",
            "tier": "HIGH_POTENTIAL",
            "source_desk": "TOP_5_BEST",
            "option_type": "CALL",
            "otm_strike": 78.0,
            "expiry_date": "2027-01-15",
            "dte_days": 28,
            "option_entry_premium": 2.00,
            "spot_at_signal": 74.50,
            "equity_stop": 71.00,
            "equity_pt1": 79.00,
            "equity_pt2": 83.00,
            "option_stop_price": 1.10,
            "option_pt1_price": 3.20,
            "status": "HIT_PT1",
            "latest_option_mark": 3.30,
            "est_option_roi_pct": 65.0,
        },
        {
            "signal_date": "2026-12-15",
            "symbol": "VRT",
            "theme": "power_grid",
            "tier": "HIGH_POTENTIAL",
            "source_desk": "DYNAMIC_DISCOVERY",
            "option_type": "CALL",
            "otm_strike": 130.0,
            "expiry_date": "2027-01-22",
            "dte_days": 28,
            "option_entry_premium": 3.10,
            "spot_at_signal": 124.00,
            "equity_stop": 118.00,
            "equity_pt1": 132.00,
            "equity_pt2": 138.00,
            "option_stop_price": 1.70,
            "option_pt1_price": 4.90,
            "status": "STOPPED_OUT",
            "latest_option_mark": 1.70,
            "est_option_roi_pct": -45.16,
        },
    ])
    mults = vault.get_adaptive_multipliers()
    assert 0.82 <= mults["by_theme"]["ai_software"]["posterior_multiplier"] <= 1.24
    assert mults["by_theme"]["ai_software"]["posterior_multiplier"] >= mults["by_theme"]["power_grid"]["posterior_multiplier"]

    attrib = vault.compute_performance_attribution(
        starting_capital=100_000.0,
        risk_pct_per_signal=1.0,
        prefer_live=False,
    )
    assert attrib["portfolio_summary"]["total_stored_signals"] == 2
    assert len(attrib["equity_curve"]) == 3
    assert len(attrib["desk_attribution"]) == 2

    csv_text = vault.export_signals_csv(prefer_live=False)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert {r["symbol"] for r in rows} == {"PLTR", "VRT"}

    csv_resp = srv.export_signal_vault_csv(prefer_live=False)
    assert csv_resp.media_type == "text/csv"
    assert "arbitragefree_signal_vault.csv" in csv_resp.headers.get("content-disposition", "")

    # 3. Live Portfolio Options Book Greeks Aggregator, SPY Delta-Hedge & Atomic Auto-Roll
    oms = OptionsPaperOMS(db_path=str(tmp_path / "book_greeks_opt.db"))
    ord1 = oms.submit_options_order(
        underlying="NVDA",
        option_type="CALL",
        strike=145.0,
        contracts=4,
        limit_price=3.20,
        structure="TOP5_BEST_OTM",
        expiry_date="2027-01-15",
        route_to_alpaca=False,
    )
    assert ord1["status"] == "PAPER_FILLED"

    book = oms.compute_book_greeks_and_roll_advisor(
        nav=100_000.0,
        include_equity_oms=False,
        prefer_live=False,
    )
    assert book["open_option_tickets"] == 1
    assert book["book_greeks"]["options_delta_shares"] > 0.0
    assert book["book_greeks"]["net_gamma_1pct_usd"] > 0.0
    assert book["book_greeks"]["net_vega_1pt_usd"] > 0.0
    assert book["book_greeks"]["net_theta_daily_usd"] < 0.0
    assert book["hedge_recommendation"]["option_hedge"]["underlying"] == "SPY"

    rolled = oms.execute_option_roll(order_id=ord1["id"], route_to_alpaca=False, prefer_live=False)
    assert rolled["closed_order_id"] == ord1["id"]
    assert rolled["new_rolled_order"]["structure"] == "ROLLED_OTM_SWING"
    assert rolled["new_rolled_order"]["status"] == "PAPER_FILLED"

    closed_after_roll = oms.get_closed_positions_ledger()
    assert closed_after_roll["summary"]["total_closed_tickets"] == 1
    assert closed_after_roll["closed_orders"][0]["status"] == "CLOSED_ROLLED"

    # 4. 09:50 ET Post-ORB Morning Top-5 Option Alert Push & All 6 New API Routes
    alert_res = dispatch_morning_top5_options_alert(
        webhook_url="",
        capital=100_000.0,
        risk_pct=1.0,
        prefer_live=False,
    )
    assert alert_res["schedule_slot_et"] == "09:50 ET"
    assert len(alert_res["picks"]) == 5
    assert "09:50 ET Post-ORB Top 5" in alert_res["briefing_text"]

    assert hasattr(domains.market_discovery, "discover_dynamic_market_breakouts_and_upgrades")
    paths = {r.path for r in srv.app.routes}
    for req_path in (
        "/api/discovery/breakouts",
        "/api/signals/vault/attribution",
        "/api/signals/vault/export.csv",
        "/api/signals/top5/dispatch-alert",
        "/api/options/book-greeks",
        "/api/options/roll",
    ):
        assert req_path in paths, f"Missing v22.0.0 route: {req_path}"


def test_self_improving_engine_research_agent_champion_challenger_aci_and_routes(tmp_path):
    import numpy as np
    from src_python import api_server as srv
    from src_python import domains
    from src_python.production_firewall_v12 import FIREWALL_V12
    from src_python.self_improving_engine import (
        FACTORS,
        PRIOR_ALPHA_WEIGHTS,
        SAFETY_CONSTITUTION,
        SelfImprovingQuantEngine,
        compute_research_primitives,
        evaluate_expression,
    )

    FIREWALL_V12.kill_switch_tripped = False
    fw_before = (FIREWALL_V12.max_order_notional, FIREWALL_V12.max_symbol_weight_pct,
                 FIREWALL_V12.price_collar_pct, FIREWALL_V12.max_orders_per_min)

    eng = SelfImprovingQuantEngine(db_path=tmp_path / "si.db", use_database_url=False)
    # Factory prior is champion and reproduces the hand-tuned weights exactly
    for rg, prior in PRIOR_ALPHA_WEIGHTS.items():
        w = eng.get_alpha_weights(rg)
        assert all(w[f] == prior[f] for f in FACTORS) and w["sentiment"] == 0.10
    assert eng.get_conformal_band_multiplier() == 1.0
    assert eng.compute_research_overlay([100.0] * 140, [101.0] * 140, [99.0] * 140, [1e6] * 140) == 0.0

    res = eng.run_cycle(prefer_live=False, trigger="pytest")
    assert res["status"] == "COMPLETED", res
    assert res["generation_version"] == 2
    assert res["constitution_intact"] is True
    assert res["oos_sessions"] >= SAFETY_CONSTITUTION["min_oos_days_for_promotion"]
    assert set(res["promotion_gate"]) == {"min_oos_days", "sharpe_beats_champion", "brier_not_worse", "deflated_sharpe_floor"}
    assert res["promoted"] == all(res["promotion_gate"].values())

    lo, hi = SAFETY_CONSTITUTION["weight_bounds_vs_prior"]
    for rg, diag in res["factor_learning"].items():
        learned = diag["learned"]
        assert abs(sum(learned.values()) - sum(PRIOR_ALPHA_WEIGHTS[rg].values())) < 1e-3
        for f in FACTORS:
            assert lo * PRIOR_ALPHA_WEIGHTS[rg][f] - 1e-3 <= learned[f] <= hi * PRIOR_ALPHA_WEIGHTS[rg][f] + 1e-3

    m_lo, m_hi = SAFETY_CONSTITUTION["conformal_multiplier_bounds"]
    assert m_lo <= eng.get_conformal_band_multiplier() <= m_hi
    assert 0.01 <= res["conformal"]["alpha_t"] <= 0.40

    for rg in ("CALM_EXPANSION", "TRANSITION", "VOLATILITY_CRISIS"):
        pol = eng.get_option_policy(rg)
        assert 0.25 <= pol["target_abs_delta"] <= 0.45 and 10 <= pol["target_dte"] <= 42
        assert pol["structure"] in ("SINGLE_LEG", "DEBIT_SPREAD")

    rs = res["research"]
    assert rs["expressions_evaluated"] >= 30
    assert rs["live_research_weight_total"] <= SAFETY_CONSTITUTION["max_research_live_weight_total"] + 1e-9
    lib = eng.get_research_library()
    for f in lib["factors"]:
        assert f["train_t"] > SAFETY_CONSTITUTION["research_min_train_tstat"]
        assert f["max_abs_corr"] < SAFETY_CONSTITUTION["research_max_abs_corr"]

    # Safe interpreter rejects anything outside the whitelist
    prims = compute_research_primitives(*(np.abs(np.random.default_rng(0).normal(100, 5, (4, 120))) for _ in range(4)))
    for bad in ({"p": "__import__"}, {"op": "eval", "a": {"p": "ret5"}}):
        try:
            evaluate_expression(bad, prims)
            assert False, "unsafe expression accepted"
        except ValueError:
            pass

    # Versioning + rollback
    res2 = eng.run_cycle(prefer_live=False, trigger="pytest-2")
    assert res2["status"] == "COMPLETED" and res2["generation_version"] == 3
    hist = eng.get_history()
    assert [g["version"] for g in hist][:3] == [3, 2, 1]
    assert eng.rollback_to_generation(1)["champion_version"] == 1
    assert eng.get_status()["champion_version"] == 1
    assert eng.rollback_to_generation(999)["status"] == "NOT_FOUND"

    st = eng.get_status()
    assert st["schedule"].startswith("Weekdays 16:20 ET")
    assert len(st["alpha_weights_table"]) == 12

    assert (FIREWALL_V12.max_order_notional, FIREWALL_V12.max_symbol_weight_pct,
            FIREWALL_V12.price_collar_pct, FIREWALL_V12.max_orders_per_min) == fw_before

    assert hasattr(domains.self_learning_lab, "run_self_improvement_cycle")
    paths = {r.path for r in srv.app.routes}
    for req_path in (
        "/api/self-improve/status",
        "/api/self-improve/run",
        "/api/self-improve/rollback",
        "/api/self-improve/research",
        "/api/self-improve/history",
    ):
        assert req_path in paths, f"Missing self-learning route: {req_path}"
    assert srv.health_check()["version"] == "25.0.0"
    assert "champion_version" in srv.get_self_improve_status()


def test_v24_committee_decluster_guardian_ratchet_governor_alpaca_sync_and_snapshot(tmp_path, monkeypatch):
    from src_python import api_server as srv
    from src_python import domains
    from src_python.live_ops_v24 import (
        IntradayPositionGuardian,
        compute_drawdown_capital_governor,
        decluster_top5_candidates,
        export_durable_state_snapshot,
        reconcile_alpaca_paper_broker,
        restore_durable_state_snapshot,
        run_adversarial_pretrade_committee,
    )
    from src_python.oms_engine import InstitutionalOMSEngine
    from src_python.options_oms_and_alerts_v17 import OptionsPaperOMS
    from src_python.production_firewall_v12 import FIREWALL_V12
    from src_python.self_improving_engine import SelfImprovingQuantEngine
    from src_python.signal_vault import SignalVaultStore, compute_top5_best_of_best_signals

    FIREWALL_V12.kill_switch_tripped = False

    # 1. Correlation De-Clusterer + 3-Agent Adversarial Debate Committee
    synth_candidates = [
        {"symbol": "NVDA", "theme": "ai_semis_power", "direction": "BULLISH", "best_of_best_score": 92.0, "option_play": {"expected_value_roi_pct": 48.0}},
        {"symbol": "AMD", "theme": "ai_semis_power", "direction": "BULLISH", "best_of_best_score": 90.0, "option_play": {"expected_value_roi_pct": 44.0}},
        {"symbol": "AVGO", "theme": "ai_semis_power", "direction": "BULLISH", "best_of_best_score": 89.0, "option_play": {"expected_value_roi_pct": 42.0}},
        {"symbol": "ARM", "theme": "ai_semis_power", "direction": "BULLISH", "best_of_best_score": 88.0, "option_play": {"expected_value_roi_pct": 40.0}},
        {"symbol": "CRWD", "theme": "fintech_cyber_cloud", "direction": "BULLISH", "best_of_best_score": 84.0, "option_play": {"expected_value_roi_pct": 36.0}},
        {"symbol": "RKLB", "theme": "biotech_space_consumer", "direction": "BULLISH", "best_of_best_score": 82.0, "option_play": {"expected_value_roi_pct": 35.0}},
        {"symbol": "SOFI", "theme": "fintech_cyber_cloud", "direction": "BULLISH", "best_of_best_score": 80.0, "option_play": {"expected_value_roi_pct": 32.0}},
    ]
    sel, diag = decluster_top5_candidates(synth_candidates, target_k=5, max_per_theme=2, max_pairwise_corr=0.72, prefer_live=False)
    assert len(sel) == 5
    semi_cnt = sum(1 for x in sel if x["theme"] == "ai_semis_power")
    assert semi_cnt <= 2, f"Theme cap breached: {semi_cnt}"
    assert diag["effective_independent_bets"] > 1.0
    assert len(diag["replaced_correlated_symbols"]) >= 1

    # Verify Top-5 offline integration carries committee_debate, capital_governor & correlation_decluster
    top5_out = compute_top5_best_of_best_signals(capital=100_000.0, risk_pct=1.0, prefer_live=False, include_dynamic_discovery=False)
    assert "capital_governor" in top5_out and "correlation_decluster" in top5_out
    first_pick = top5_out["top5_signals"][0]
    assert "committee_debate" in first_pick
    cm = first_pick["committee_debate"]
    assert set(cm["agents"]) == {"bull_catalyst", "bear_auditor", "vol_execution"}
    assert "Hard exit if" in cm["hard_invalidation_trigger"]

    # Earnings blackout forces committee recommendation toward DEFINED_RISK_DEBIT_SPREAD
    blackout_pick = {**first_pick, "earnings_blackout": True, "days_to_earnings": 3}
    cm_bo = run_adversarial_pretrade_committee(blackout_pick)
    assert cm_bo["recommended_execution_structure"] == "DEFINED_RISK_DEBIT_SPREAD"

    # 2. Intraday Position Guardian + Breakeven & Runner Trailing-Stop Ratchet
    opt_oms = OptionsPaperOMS(db_path=str(tmp_path / "opt_oms.db"))
    vault = SignalVaultStore(db_path=str(tmp_path / "vault.db"))
    guardian = IntradayPositionGuardian(db_path=tmp_path / "guardian.db", use_database_url=False)

    ticket = opt_oms.submit_options_order(
        underlying="NVDA",
        option_type="CALL",
        strike=145.0,
        contracts=2,
        limit_price=2.00,
        structure="TOP5_BEST_OTM",
        side="BUY",
        expiry_date="2027-02-19",
        route_to_alpaca=False,
    )
    oid = ticket["id"]

    # Simulate MTM climbing to +30% ROI ($2.60 vs $2.00 entry) -> arms BREAKEVEN_LOCK (+3.0% floor)
    monkeypatch.setattr(
        opt_oms,
        "mark_blotter_to_market",
        lambda limit=60, prefer_live=True: {
            "orders": [{
                "id": oid, "underlying": "NVDA", "occ_symbol": ticket["occ_symbol"],
                "status": "PAPER_FILLED", "net_type": "DEBIT", "limit_price": 2.00,
                "contracts": 2, "notional_usd": 400.0, "max_loss_usd": 400.0,
                "mtm_unit_price": 2.60, "unrealized_pnl_usd": 120.0,
            }]
        },
    )
    g1 = guardian.run_guardian_scan(prefer_live=False, auto_execute_oms_exits=True, options_oms=opt_oms, signal_vault=vault)
    assert g1["ratcheted_open_positions_count"] == 1
    assert g1["ratcheted_open_positions"][0]["ratchet_tier"] == "BREAKEVEN_LOCK"
    assert g1["ratcheted_open_positions"][0]["ratchet_floor_roi_pct"] == 3.0
    assert any(a["event_type"] == "PT1_HIT_LOCK_BE" for a in g1["new_alerts"])

    # Simulate MTM retracing to +2.0% ROI ($2.04) -> triggers CLOSED_GUARDIAN_RATCHET profit lock!
    monkeypatch.setattr(
        opt_oms,
        "mark_blotter_to_market",
        lambda limit=60, prefer_live=True: {
            "orders": [{
                "id": oid, "underlying": "NVDA", "occ_symbol": ticket["occ_symbol"],
                "status": "PAPER_FILLED", "net_type": "DEBIT", "limit_price": 2.00,
                "contracts": 2, "notional_usd": 400.0, "max_loss_usd": 400.0,
                "mtm_unit_price": 2.04, "unrealized_pnl_usd": 8.0,
            }]
        },
    )
    g2 = guardian.run_guardian_scan(prefer_live=False, auto_execute_oms_exits=True, options_oms=opt_oms, signal_vault=vault)
    assert g2["oms_auto_closed_count"] == 1
    assert g2["oms_auto_closed"][0]["exit_status"] == "CLOSED_GUARDIAN_RATCHET"
    assert any(a["event_type"] == "RATCHET_PROFIT_LOCK_EXIT" for a in g2["new_alerts"])

    # 3. Drawdown-Adaptive Capital Governor & Two-Way Alpaca Paper Reconciliation
    gov_clean = compute_drawdown_capital_governor(100_000.0, 1.0, signal_vault=vault, options_oms=opt_oms)
    assert gov_clean["governor_regime"] == "NORMAL_EXPANSION" and gov_clean["size_multiplier"] == 1.0

    # Inject 4 consecutive stopped-out vault signals -> loss streak >= 3 triggers CAUTION_THROTTLE (0.65x)
    for k in range(4):
        vault.record_signal({
            "signal_date": f"2026-12-2{k}",
            "symbol": f"TST{k}",
            "company_name": "Test Co",
            "sector": "Tech",
            "tier": "HIGH_POTENTIAL",
            "theme": "ai_software",
            "source_desk": "TOP_5_BEST",
            "direction": "BULLISH",
            "conviction_score": 72.0,
            "win_prob_pct": 58.0,
            "spot_at_signal": 50.0,
            "option_type": "CALL",
            "otm_strike": 52.5,
            "expiry_date": "2027-01-15",
            "dte_days": 21,
            "occ_symbol": f"TST{k}270115C00052500",
            "option_entry_premium": 1.50,
            "status": "STOPPED_OUT",
            "latest_spot": 47.0,
            "underlying_move_pct": -6.0,
            "latest_option_mark": 0.60,
            "est_option_roi_pct": -85.0,
        })
    gov_dd = compute_drawdown_capital_governor(100_000.0, 1.0, signal_vault=vault, options_oms=opt_oms)
    assert gov_dd["governor_regime"] in ("CAUTION_THROTTLE", "DEFENSIVE_PRESERVATION")
    assert gov_dd["size_multiplier"] <= 0.65

    # Mock Alpaca Paper broker with 1 equity + 1 OCC option contract not yet in local OMS
    eq_oms = InstitutionalOMSEngine(db_path=tmp_path / "eq_oms.db")
    opt_oms_sync = OptionsPaperOMS(db_path=str(tmp_path / "opt_sync.db"))

    def _fake_alpaca(path: str, method: str = "GET", payload=None):
        if path == "/account":
            return {"equity": "104250.00", "buying_power": "198500.00", "last_equity": "103000.00"}
        if path == "/positions":
            return [
                {"symbol": "PLTR", "qty": "25", "avg_entry_price": "68.40", "current_price": "71.10"},
                {"symbol": "NVDA270219C00145000", "qty": "3", "avg_entry_price": "4.20", "current_price": "5.10"},
            ]
        return []

    monkeypatch.setattr(eq_oms, "_alpaca_request", _fake_alpaca)
    sync_res = reconcile_alpaca_paper_broker(import_missing=True, oms_engine=eq_oms, options_oms=opt_oms_sync)
    assert sync_res["connected"] is True
    assert sync_res["imported_count"] == 2
    assert sync_res["day_pnl_usd"] == 1250.0
    assert any(o["symbol"] == "PLTR" for o in eq_oms.get_blotter()["orders"])
    assert any(o["occ_symbol"] == "NVDA270219C00145000" for o in opt_oms_sync.get_blotter())

    # 4. Signed Durable State Snapshot Export & Restore + Tamper Rejection
    monkeypatch.setenv("SNAPSHOT_SIGNING_KEY", "unit-test-hmac-secret-key-24")
    si_src = SelfImprovingQuantEngine(db_path=tmp_path / "si_src.db", use_database_url=False)
    bundle = export_durable_state_snapshot(
        self_improver=si_src, signal_vault=vault, options_oms=opt_oms_sync, oms_engine=eq_oms, guardian=guardian
    )
    assert bundle["schema_version"] == "24.0.0" and bundle["signed"] is True
    assert bundle["row_counts"]["signal_vault_rows"] >= 4
    assert bundle["row_counts"]["option_orders"] >= 1

    # Tamper detection
    bad_bundle = {**bundle, "hmac_sha256": "0" * 64}
    try:
        restore_durable_state_snapshot(bad_bundle, mode="merge", self_improver=si_src, signal_vault=vault, options_oms=opt_oms_sync, oms_engine=eq_oms, guardian=guardian)
        assert False, "Expected ValueError on tampered HMAC"
    except ValueError:
        pass

    # Clean restore into empty target databases
    si_dst = SelfImprovingQuantEngine(db_path=tmp_path / "si_dst.db", use_database_url=False)
    vault_dst = SignalVaultStore(db_path=str(tmp_path / "vault_dst.db"))
    opt_dst = OptionsPaperOMS(db_path=str(tmp_path / "opt_dst.db"))
    eq_dst = InstitutionalOMSEngine(db_path=tmp_path / "eq_dst.db")
    guard_dst = IntradayPositionGuardian(db_path=tmp_path / "guard_dst.db", use_database_url=False)

    rest = restore_durable_state_snapshot(
        bundle, mode="replace", self_improver=si_dst, signal_vault=vault_dst,
        options_oms=opt_dst, oms_engine=eq_dst, guardian=guard_dst,
    )
    assert rest["status"] == "RESTORED" and rest["hmac_verified"] is True
    assert len(vault_dst.list_signals(refresh_mtm=False)["signals"]) == bundle["row_counts"]["signal_vault_rows"]
    assert len(opt_dst.get_blotter()) == bundle["row_counts"]["option_orders"]
    assert len(eq_dst.get_blotter()["orders"]) == bundle["row_counts"]["equity_orders"]
    monkeypatch.delenv("SNAPSHOT_SIGNING_KEY", raising=False)

    # 5. Domain export & API Route Verification
    assert hasattr(domains.live_trading_ops, "POSITION_GUARDIAN")
    paths = {r.path for r in srv.app.routes}
    for req_path in (
        "/api/guardian/status",
        "/api/guardian/run",
        "/api/risk/capital-governor",
        "/api/oms/alpaca/reconcile",
        "/api/state/snapshot/export",
        "/api/state/snapshot/restore",
    ):
        assert req_path in paths, f"Missing v24.0.0 route: {req_path}"


def test_v25_1hz_realtime_stream_cpp17_option_repricer_and_1s_guardian_triggers(tmp_path):
    from datetime import datetime, timedelta, timezone
    from src_python import api_server as srv
    from src_python import domains
    from src_python.live_ops_v24 import IntradayPositionGuardian
    from src_python.options_oms_and_alerts_v17 import OptionsPaperOMS
    from src_python.production_firewall_v12 import FIREWALL_V12
    from src_python.realtime_stream_v25 import LiveTickStreamHub
    from src_python.signal_vault import SignalVaultStore

    FIREWALL_V12.kill_switch_tripped = False

    hub = LiveTickStreamHub()
    opt_oms = OptionsPaperOMS(db_path=str(tmp_path / "opt25.db"))
    vault = SignalVaultStore(db_path=str(tmp_path / "vault25.db"))
    guardian = IntradayPositionGuardian(db_path=tmp_path / "guard25.db", use_database_url=False)

    exp_iso = (datetime.now(timezone.utc).date() + timedelta(days=21)).isoformat()

    # Submit an open NVDA $145 CALL @ $3.20 in OptionsPaperOMS
    ticket = opt_oms.submit_options_order(
        underlying="NVDA",
        option_type="CALL",
        strike=145.0,
        contracts=2,
        limit_price=3.20,
        structure="TOP5_BEST_OTM",
        side="BUY",
        expiry_date=exp_iso,
        route_to_alpaca=False,
    )
    assert ticket["status"] == "PAPER_FILLED"

    # Record an ACTIVE PLTR $75 CALL in SignalVaultStore
    vault.record_signal({
        "signal_date": datetime.now(timezone.utc).date().isoformat(),
        "symbol": "PLTR",
        "company_name": "Palantir Technologies",
        "sector": "Software",
        "tier": "HIGH_POTENTIAL",
        "theme": "ai_software",
        "source_desk": "TOP_5_BEST",
        "direction": "BULLISH",
        "conviction_score": 84.0,
        "win_prob_pct": 63.0,
        "spot_at_signal": 70.0,
        "equity_entry": 70.0,
        "equity_stop": 66.5,
        "equity_pt1": 74.0,
        "equity_pt2": 79.0,
        "option_type": "CALL",
        "otm_strike": 75.0,
        "expiry_date": exp_iso,
        "dte_days": 21,
        "occ_symbol": f"PLTR{exp_iso[2:4]}{exp_iso[5:7]}{exp_iso[8:10]}C00075000",
        "option_entry_premium": 1.80,
        "option_iv_pct": 48.0,
        "option_stop_price": 0.95,
        "option_pt1_price": 2.90,
        "status": "ACTIVE",
    })

    tracked = hub.subscribe_symbols(["SMCI", "RKLB"])
    assert "SMCI" in tracked and "RKLB" in tracked

    hub.refresh_batch_snapshot_once(prefer_live=False)
    hub.refresh_crypto_l2_once(prefer_live=False)
    hub.refresh_active_contracts(signal_vault=vault, options_oms=opt_oms, force=True)

    # Tick 1: Moderate underlying rally -> NVDA @ $143.20 (~+35% opt ROI -> arms PT1 breakeven), PLTR @ $74.60 (crosses PLTR PT1 $74.0!)
    hub.ingest_equity_tick("NVDA", price=143.20, bid=143.18, ask=143.22, prev_close=138.0, provider="ALPACA_IEX_WS_TRADE")
    hub.ingest_equity_tick("PLTR", price=74.60, bid=74.58, ask=74.62, prev_close=70.0, provider="FINNHUB_WS_TRADE")

    frame1 = hub.build_1hz_frame(evaluate_guardian=True, guardian=guardian, options_oms=opt_oms, signal_vault=vault)
    assert frame1["type"] == "live_1hz_frame" and frame1["cadence_hz"] == 1.0
    assert frame1["stream_health"]["cpp17_reprice_latency_ms"] < 35.0
    assert len(frame1["equity_ticks"]) >= 5
    assert len(frame1["option_ticks"]) == 2
    assert any(a["event_type"] == "PT1_HIT_LOCK_BE" for a in frame1["guardian_flash_alerts"])

    # Verify PLTR transitioned to HIT_PT1 within 1 tick
    v_rows = vault.list_signals(refresh_mtm=False)["signals"]
    assert v_rows[0]["status"] == "HIT_PT1"

    # Tick 2: NVDA surges to $154.00 -> option mark > $9.00 (> +65% PT2 target) -> 1-second Guardian auto-closes ticket!
    hub.ingest_equity_tick("NVDA", price=154.00, bid=153.95, ask=154.05, prev_close=138.0, provider="ALPACA_IEX_WS_TRADE")
    frame2 = hub.build_1hz_frame(evaluate_guardian=True, guardian=guardian, options_oms=opt_oms, signal_vault=vault)
    assert any(a["event_type"] == "PT2_TARGET_EXIT" for a in frame2["guardian_flash_alerts"])
    closed = opt_oms.get_closed_positions_ledger()
    assert closed["summary"]["total_closed_tickets"] == 1
    assert closed["closed_orders"][0]["status"] == "CLOSED_GUARDIAN_PT2"

    # API routes & domain registration
    assert hasattr(domains.realtime_stream, "LIVE_STREAM_HUB")
    paths = {r.path for r in srv.app.routes}
    for req_path in ("/api/stream/snapshot", "/api/stream/subscribe", "/ws/stream"):
        assert req_path in paths, f"Missing v25.0.0 streaming route: {req_path}"
    snap_api = srv.get_realtime_stream_snapshot(prefer_live=False)
    assert snap_api["cadence_hz"] == 1.0
