import asyncio
from contextlib import asynccontextmanager
import gc
import hmac
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
torch.set_num_threads(1)
from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

import quant_math
from src_python.alpha_engine import InstitutionalAlphaEngine
from src_python.altdata_portfolio_v11 import (
    analyze_sec_altdata_and_uoa,
    compute_hrp_and_black_litterman,
    run_historical_crisis_replay,
)
from src_python.catalyst_pead_v15 import (
    analyze_earnings_pead_and_iv_crush,
    scan_pead_and_iv_crush_universe,
)
from src_python.cio_brain_v13 import (
    compute_cio_unified_conviction,
    run_friction_event_backtest,
    scan_top_cio_convictions,
)
from src_python.closed_loop_v19 import CLOSED_LOOP_GRADER_V19
from src_python.derivatives_v10 import (
    compute_bootstrapped_yield_curve,
    compute_essvi_and_bates_svj,
    compute_path_signature_lead_lag,
    compute_variance_swap_and_dispersion,
)
from src_python.dupire_and_scanner import calibrate_live_chain_and_scan
from src_python.earnings_1dte_engine_v16 import (
    get_upcoming_earnings_calendar,
    predict_post_earnings_and_1dte_otm,
)
from src_python.earnings_intel_v18 import scan_t1_earnings_universe_v18
from src_python.econophysics_and_control import (
    compute_almgren_chriss_schedule,
    compute_breeden_litzenberger_tail_pdf,
    compute_rmt_marchenko_pastur_and_mst,
)
from src_python.fundamentals_and_ml import get_candlestick_and_ridge_alpha, get_fundamentals_and_sec_filings
from src_python.gex_and_payoff import compute_dealer_gex_and_skew, compute_strategy_payoff_heatmap
from src_python.historical_backtest import InstitutionalBacktester
from src_python.hmm_conformal_deephedge import (
    compute_conformal_sl_pt,
    fit_3state_gaussian_hmm,
    run_deep_hedging_cvar_benchmark,
)
from src_python.institutional_feeds import INSTITUTIONAL_FEEDS
from src_python.institutional_ml_v8 import (
    compute_cross_sectional_7factor_neutralizer,
    compute_triple_barrier_meta_labeling,
    run_cpcv_dsr_pbo,
)
from src_python.institutional_peak_v18 import (
    audit_platform_live_provenance,
    compute_dynamic_kelly_cvar_allocator,
    compute_forensic_accounting_and_quality,
    compute_kalman_stacking_forecast,
)
from src_python.intraday_0dte_v19 import analyze_intraday_0dte_and_dealer_flows
from src_python.lake_shadow_macro_v14 import (
    SIGNAL_LAKE_V14,
    compute_cross_asset_macro_parity,
    compute_shadow_ab_leaderboard,
)
from src_python.macro_regime_ensemble import evaluate_macro_regime_gate, run_macro_gated_5d_ensemble
from src_python.market_discovery import discover_dynamic_market_breakouts_and_upgrades
from src_python.microstructure_v9 import (
    compute_avellaneda_stoikov_and_propagator,
    compute_live_l2_ofi_and_microprice,
    compute_live_tca_tearsheet,
    compute_vpin_kyle_and_hawkes,
)
from src_python.neural_greeks import NeuralGreeksCalculator
from src_python.oms_engine import OMS_ENGINE
from src_python.options_oms_and_alerts_v17 import OPTIONS_OMS_V17, dispatch_t1_earnings_alert
from src_python.portfolio_optimizer import optimize_institutional_portfolio
from src_python.production_firewall_v12 import (
    FIREWALL_V12,
    compute_model_drift_monitor,
    evaluate_multileg_strategy,
    generate_institutional_tearsheet_html,
)
from src_python.risk_management import PortfolioRiskEngine
from src_python.scheduler_and_persistence_v16 import SCHEDULER_V16
from src_python.season_earnings_backtest_v20 import run_season_wide_earnings_backtest_v20
from src_python.sector_and_book_risk import compute_live_book_risk, get_sector_rotation_heatmap
from src_python.signal_vault import (
    SIGNAL_VAULT,
    compute_top5_best_of_best_signals,
    dispatch_morning_top5_options_alert,
    log_alpha_scan_signals_to_vault,
    log_earnings_t1_to_vault,
    log_intraday_0dte_to_vault,
    scan_live_sec_8k_and_pead_catalysts,
)
from src_python.live_ops_v24 import (
    POSITION_GUARDIAN,
    compute_drawdown_capital_governor,
    export_durable_state_snapshot,
    reconcile_alpaca_paper_broker,
    restore_durable_state_snapshot,
)
from src_python.realtime_stream_v25 import LIVE_STREAM_HUB
from src_python.self_improving_engine import (
    SELF_IMPROVER,
    get_self_improvement_status,
    rollback_to_generation,
    run_self_improvement_cycle,
)
from src_python.stat_arb import analyze_cointegrated_pair, scan_stat_arb_pairs
from src_python.stochastic_vol import StochasticVolatilityEngine
from src_python.trade_journal_and_autopilot import AUTOPILOT_ENGINE, get_realized_trade_journal
from src_python.train_pinn import train_arbitrage_free_pinn
from src_python.walkforward_alpha import run_walkforward_alpha_backtest
from src_python.watchlists_and_alerts import WATCHLIST_ENGINE

_SCHEDULER_FIRED_SLOTS: set[str] = set()


def _configured_admin_token() -> str:
    return os.getenv("ADMIN_API_TOKEN", "").strip()


def require_admin_token(
    x_admin_token: str = Header(default="", alias="X-Admin-Token"),
    authorization: str = Header(default="", alias="Authorization"),
) -> bool:
    """
    Production Write-Endpoint Gate:
      - No-op when ADMIN_API_TOKEN is unset/empty (smooth local & demo ergonomics).
      - Enforces constant-time token comparison via `X-Admin-Token` or `Authorization: Bearer <token>`
        on all OMS, kill-switch, autopilot, alert-dispatch, and database mutation routes when set.
    """
    expected = _configured_admin_token()
    if not expected:
        return True
    candidate = (x_admin_token or "").strip()
    if not candidate and authorization and authorization.lower().startswith("bearer "):
        candidate = authorization[7:].strip()
    if not candidate or not hmac.compare_digest(candidate, expected):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: valid ADMIN_API_TOKEN required via X-Admin-Token or Authorization Bearer header.",
        )
    return True


@asynccontextmanager
async def _app_lifespan(app: FastAPI):
    async def _loop():
        from datetime import datetime
        from zoneinfo import ZoneInfo
        et = ZoneInfo("America/New_York")
        cio_slots = {"09:35", "12:00", "15:45"}
        while True:
            try:
                if len(_SCHEDULER_FIRED_SLOTS) > 2000:
                    _SCHEDULER_FIRED_SLOTS.clear()
                now_et = datetime.now(et)
                hhmm = now_et.strftime("%H:%M")
                day_str = now_et.strftime("%Y-%m-%d")
                day_key = f"{day_str}_{hhmm}"
                if now_et.weekday() < 5:
                    if day_key not in _SCHEDULER_FIRED_SLOTS:
                        if hhmm in cio_slots:
                            _SCHEDULER_FIRED_SLOTS.add(day_key)
                            await asyncio.to_thread(SCHEDULER_V16.run_scheduled_cycle, True, "")
                        elif hhmm == "09:40":
                            _SCHEDULER_FIRED_SLOTS.add(day_key)
                            await asyncio.to_thread(CLOSED_LOOP_GRADER_V19.run_t_plus_1_auto_grader, True)
                            await asyncio.to_thread(OPTIONS_OMS_V17.close_due_and_t1_positions, False, 45.0, -45.0, True, False)
                        elif hhmm == "09:50":
                            _SCHEDULER_FIRED_SLOTS.add(day_key)
                            await asyncio.to_thread(dispatch_morning_top5_options_alert, "", 100_000.0, 1.0, True)
                        elif hhmm == "15:30":
                            _SCHEDULER_FIRED_SLOTS.add(day_key)
                            await asyncio.to_thread(dispatch_t1_earnings_alert, "", True, 3)
                        elif hhmm == "16:20":
                            _SCHEDULER_FIRED_SLOTS.add(day_key)
                            await asyncio.to_thread(run_self_improvement_cycle, True, "scheduled_16:20_ET")

                    # Continuous 5-minute Market-Hours Intraday Position Guardian Sweep (09:35 - 16:00 ET)
                    mins_since_midnight = now_et.hour * 60 + now_et.minute
                    guardian_key = f"{day_str}_guardian_{hhmm}"
                    if (9 * 60 + 35) <= mins_since_midnight <= (16 * 60) and (now_et.minute % 5 == 0) and guardian_key not in _SCHEDULER_FIRED_SLOTS:
                        _SCHEDULER_FIRED_SLOTS.add(guardian_key)
                        await asyncio.to_thread(POSITION_GUARDIAN.run_guardian_scan, True, True, "")
            except Exception:
                pass
            await asyncio.sleep(45.0)

    await LIVE_STREAM_HUB.start()
    task = asyncio.create_task(_loop())
    try:
        yield
    finally:
        task.cancel()
        await LIVE_STREAM_HUB.stop()


app = FastAPI(
    title="ArbitrageFree — Quantitative Research & Execution Terminal API",
    version="25.0.0",
    lifespan=_app_lifespan,
    description=(
        "Production-Ready Institutional Quant Platform: 1-Second (1 Hz) Multi-Feed Real-Time WebSocket Hub (Alpaca IEX WS + Finnhub WS + "
        "42-Symbol Batch Snapshot + 24/7 L2 Depth) with Sub-Millisecond C++17 Live Option Re-Pricer & 1-Second Position Guardian Triggering, "
        "De-Clustered Top-5 Best-of-Best OTM Options Signal Selector with 3-Agent Debate Committee, Drawdown Capital Governor, Two-Way "
        "Alpaca Broker Sync, Signed State Vault Backup/Restore, Autonomous Self-Learning AI Lab (16:20 ET), and Multi-Leg Atomic Options OMS."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CPP_ENGINE = quant_math.AnalyticalPricingEngine()
ALPHA_ENGINE = InstitutionalAlphaEngine(prefer_live=True)
FRONTEND_PATH = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
_PINN_CACHE: dict | None = None
_ENDPOINT_TTL_CACHE: dict[str, tuple[float, object]] = {}


def _ttl_cached(key: str, ttl_sec: float, fn):
    now = time.time()
    hit = _ENDPOINT_TTL_CACHE.get(key)
    if hit and (now - hit[0]) < ttl_sec:
        return hit[1]
    val = fn()
    _ENDPOINT_TTL_CACHE[key] = (now, val)
    return val


def _get_or_train_pinn(epochs: int = 120, spot: float = 100.0, rate: float = 0.05) -> dict:
    global _PINN_CACHE
    if _PINN_CACHE is None:
        _PINN_CACHE = train_arbitrage_free_pinn(epochs=epochs, spot=spot, rate=rate)
    return _PINN_CACHE


class PricingRequest(BaseModel):
    spot: float = Field(100.0, gt=0)
    strike: float = Field(100.0, gt=0)
    maturity: float = Field(1.0, gt=0, le=10.0)
    rate: float = Field(0.05, ge=-0.05, le=0.25)
    sigma: float = Field(0.22, gt=0.001, le=3.0)
    is_call: bool = True
    dividend_yield: float = 0.0
    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.045
    sigma_v: float = 0.35
    rho: float = -0.65


class PINNTrainRequest(BaseModel):
    epochs: int = Field(120, ge=20, le=300)
    spot: float = Field(100.0, gt=0)
    rate: float = Field(0.05, ge=0.0, le=0.2)
    lambda_calendar: float = Field(25.0, ge=0.0)
    lambda_butterfly: float = Field(60.0, ge=0.0)
    lambda_monotonicity: float = Field(15.0, ge=0.0)


class LiveChainScanRequest(BaseModel):
    symbol: str = "SPY"
    epochs: int = Field(100, ge=30, le=250)
    prefer_live: bool = True


class AlphaScanRequest(BaseModel):
    portfolio_capital: float = Field(1_000_000.0, gt=1000)
    risk_per_trade_pct: float = Field(1.0, ge=0.1, le=5.0)
    prefer_live: bool = True
    seed_offset: int = 0
    include_news: bool = True
    universe_mode: str = "core"


class WalkForwardRequest(BaseModel):
    initial_capital: float = Field(1_000_000.0, gt=1000)
    holding_horizon: int = Field(10, ge=3, le=30)
    fee_bps: float = Field(2.0, ge=0.0, le=25.0)
    slippage_bps: float = Field(3.0, ge=0.0, le=25.0)
    prefer_live: bool = True


class PortfolioOptRequest(BaseModel):
    mode: str = "beta_neutral"  # beta_neutral | risk_parity | max_sharpe
    max_single_weight: float = Field(0.15, ge=0.05, le=0.40)
    target_gross_leverage: float = Field(1.0, ge=0.2, le=2.0)
    prefer_live: bool = True


class BacktestRequest(BaseModel):
    initial_capital: float = Field(1_000_000.0, gt=1000)
    n_days: int = Field(252, ge=30, le=504)
    spot0: float = Field(450.0, gt=1)
    implied_vol: float = Field(0.22, gt=0.05, le=1.5)
    realized_vol: float = Field(0.17, gt=0.05, le=1.5)
    contracts: int = Field(25, ge=1, le=500)
    seed: int = 42


class OrderRequest(BaseModel):
    symbol: str
    side: str  # BUY | SELL
    quantity: int
    spot_price: float
    limit_price: float
    stop_loss: float
    pt1: float
    pt2: float
    algo: str = "TWAP"
    slices: int = 4
    route_to_alpaca: bool = False


class KillSwitchRequest(BaseModel):
    active: bool


@app.get("/")
def serve_frontend():
    if FRONTEND_PATH.exists():
        return FileResponse(str(FRONTEND_PATH))
    return {"status": "ok", "message": "ArbitrageFree Quantitative Terminal API running."}


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "version": "25.0.0",
        "cpp_engine": "quant_math v22.0 (C++17 European/American PDE/Heston/SABR/rBergomi/Hawkes/eSSVI/Bates + Charm/Vanna/Vomma/Speed/Color)",
        "torch_version": torch.__version__,
        "signal_vault_backend": SIGNAL_VAULT.backend,
        "admin_auth_configured": bool(_configured_admin_token()),
        "self_learning": SELF_IMPROVER.get_status_light(),
        "position_guardian_backend": POSITION_GUARDIAN.backend,
        "realtime_stream_cadence_hz": 1.0,
    }


@app.get("/api/macro/live")
def live_macro_and_providers():
    return INSTITUTIONAL_FEEDS.get_provider_overview()


@app.get("/api/symbols/search")
def search_us_market_symbols(q: str = "", limit: int = 15):
    return INSTITUTIONAL_FEEDS.search_us_symbols(q, limit=min(50, max(1, limit)))


class SingleAlphaRequest(BaseModel):
    symbol: str
    name: str = ""
    portfolio_capital: float = Field(1_000_000.0, gt=1000)
    risk_per_trade_pct: float = Field(1.0, ge=0.1, le=5.0)
    prefer_live: bool = True


@app.post("/api/alpha/analyze")
def analyze_single_us_stock(req: SingleAlphaRequest):
    from src_python.live_market_data import UNIVERSE_BY_SYMBOL
    sym = req.symbol.strip().upper()
    engine = InstitutionalAlphaEngine(prefer_live=req.prefer_live)
    known = UNIVERSE_BY_SYMBOL.get(sym, {})
    spec = {
        "symbol": sym,
        "name": req.name or known.get("name") or f"{sym} (US Listed)",
        "sector": known.get("sector", "US Equity"),
        "tier": known.get("tier", "HIGH_POTENTIAL"),
        "theme": known.get("theme", "custom_search"),
        "base_price": known.get("base_price", 150.0),
        "base_vol": known.get("base_vol", 0.35),
        "drift": known.get("drift", 0.12),
    }
    sig = engine.analyze_symbol(
        spec,
        portfolio_capital=req.portfolio_capital,
        risk_per_trade_pct=req.risk_per_trade_pct,
        include_news=True,
    )
    if req.prefer_live and sig.get("side") in ("LONG", "SHORT"):
        try:
            log_alpha_scan_signals_to_vault({"signals": [sig]}, max_to_store=1)
        except Exception:
            pass
    return sig


@app.post("/api/price")
def compute_option_pricing(req: PricingRequest):
    t0 = time.perf_counter()
    g = CPP_ENGINE.black_scholes_greeks(req.spot, req.strike, req.maturity, req.rate, req.sigma, req.is_call)
    am = CPP_ENGINE.american_option_pde(
        req.spot, req.strike, req.maturity, req.rate, req.sigma, req.is_call, req.dividend_yield, 140, 140
    )
    heston_call = CPP_ENGINE.heston_call(
        req.spot, req.strike, req.maturity, req.rate, req.v0, req.kappa, req.theta, req.sigma_v, req.rho
    )
    heston_price = heston_call if req.is_call else max(0.0, heston_call - req.spot + req.strike * np.exp(-req.rate * req.maturity))
    iv_roundtrip = CPP_ENGINE.implied_volatility(g.price, req.spot, req.strike, req.maturity, req.rate, req.is_call)
    latency_us = (time.perf_counter() - t0) * 1e6

    # Parallel multi-core C++17 batch benchmark (50,000 options)
    n_batch = 50000
    tb0 = time.perf_counter()
    CPP_ENGINE.parallel_batch_black_scholes(
        [req.spot] * n_batch, [req.strike] * n_batch, [req.maturity] * n_batch,
        [req.rate] * n_batch, [req.sigma] * n_batch, req.is_call
    )
    batch_ms = (time.perf_counter() - tb0) * 1000.0

    return {
        "bs_price": round(g.price, 4),
        "american_price": round(am.price, 4),
        "early_exercise_premium": round(am.early_exercise_premium, 4),
        "heston_price": round(heston_price, 4),
        "iv_roundtrip_pct": round(iv_roundtrip * 100.0, 4),
        "greeks": {
            "delta": round(g.delta, 5),
            "gamma": round(g.gamma, 5),
            "vega": round(g.vega, 4),
            "theta_annual": round(g.theta, 4),
            "theta_daily": round(g.theta / 365.0, 4),
            "rho": round(g.rho, 4),
            "vanna": round(g.vanna, 5),
            "volga": round(g.volga, 4),
        },
        "american_greeks": {
            "delta": round(am.delta, 5),
            "gamma": round(am.gamma, 5),
            "theta_daily": round(am.theta / 365.0, 4),
        },
        "latency_us": round(latency_us, 2),
        "parallel_50k_ms": round(batch_ms, 2),
        "ns_per_call": round((batch_ms * 1e6) / n_batch, 1),
    }


@app.get("/api/pinn/surface")
def get_pinn_surface():
    res = _get_or_train_pinn()
    return {k: v for k, v in res.items() if k != "model"}


@app.post("/api/pinn/train")
def retrain_pinn_surface(req: PINNTrainRequest):
    global _PINN_CACHE
    _PINN_CACHE = train_arbitrage_free_pinn(
        epochs=req.epochs,
        spot=req.spot,
        rate=req.rate,
        lambda_calendar=req.lambda_calendar,
        lambda_butterfly=req.lambda_butterfly,
        lambda_monotonicity=req.lambda_monotonicity,
    )
    model = _PINN_CACHE["model"]
    calc = NeuralGreeksCalculator(model)
    strikes_t = torch.tensor(_PINN_CACHE["strikes"], dtype=torch.float32).unsqueeze(-1)
    mid_T = float(_PINN_CACHE["maturities"][len(_PINN_CACHE["maturities"]) // 2])
    mats_t = torch.full_like(strikes_t, mid_T)
    ng = calc.compute_greeks(strikes_t, mats_t, spot=req.spot, rate=req.rate)

    payload = {k: v for k, v in _PINN_CACHE.items() if k != "model"}
    payload["neural_greeks_slice"] = {
        "maturity": mid_T,
        "strikes": _PINN_CACHE["strikes"],
        "delta": [round(float(x), 4) for x in ng["delta"].squeeze().tolist()],
        "gamma": [round(float(x), 5) for x in ng["gamma"].squeeze().tolist()],
        "risk_neutral_density": [round(float(x), 5) for x in ng["risk_neutral_density"].squeeze().tolist()],
    }
    return payload


@app.post("/api/scanner/live-chain")
def scan_live_options_chain(req: LiveChainScanRequest):
    return calibrate_live_chain_and_scan(symbol=req.symbol, epochs=req.epochs, prefer_live=req.prefer_live)


@app.post("/api/alpha/scan")
def scan_alpha_signals(req: AlphaScanRequest):
    engine = InstitutionalAlphaEngine(prefer_live=req.prefer_live)
    res = engine.scan_universe(
        portfolio_capital=req.portfolio_capital,
        risk_per_trade_pct=req.risk_per_trade_pct,
        seed_offset=req.seed_offset,
        include_news=req.include_news,
        universe_mode=req.universe_mode,
    )
    if req.prefer_live:
        try:
            log_alpha_scan_signals_to_vault(res, max_to_store=8)
        except Exception:
            pass
    return res


@app.get("/api/alpha/scan")
def get_alpha_signals(
    portfolio_capital: float = 1_000_000.0,
    risk_per_trade_pct: float = 1.0,
    universe_mode: str = "all_potential",
    prefer_live: bool = True,
):
    def _run():
        engine = InstitutionalAlphaEngine(prefer_live=prefer_live)
        res = engine.scan_universe(
            portfolio_capital=portfolio_capital,
            risk_per_trade_pct=risk_per_trade_pct,
            universe_mode=universe_mode,
        )
        if prefer_live:
            try:
                log_alpha_scan_signals_to_vault(res, max_to_store=8)
            except Exception:
                pass
        return res

    return _ttl_cached(
        f"alpha_scan_get:{round(portfolio_capital)}:{round(risk_per_trade_pct,2)}:{universe_mode}:{prefer_live}",
        75.0,
        _run,
    )


@app.post("/api/alpha/walkforward")
def run_alpha_walkforward(req: WalkForwardRequest):
    return run_walkforward_alpha_backtest(
        initial_capital=req.initial_capital,
        holding_horizon=req.holding_horizon,
        fee_bps=req.fee_bps,
        slippage_bps=req.slippage_bps,
        prefer_live=req.prefer_live,
    )


@app.post("/api/portfolio/optimize")
def optimize_portfolio(req: PortfolioOptRequest):
    engine = InstitutionalAlphaEngine(prefer_live=req.prefer_live)
    alpha_res = engine.scan_universe(include_news=False)
    return optimize_institutional_portfolio(
        alpha_signals=alpha_res["signals"],
        mode=req.mode,
        max_single_weight=req.max_single_weight,
        target_gross_leverage=req.target_gross_leverage,
        prefer_live=req.prefer_live,
    )


@app.post("/api/backtest")
def run_backtest(req: BacktestRequest):
    bt = InstitutionalBacktester(initial_capital=req.initial_capital)
    res = bt.run_delta_hedged_backtest(
        n_days=req.n_days,
        spot0=req.spot0,
        implied_vol=req.implied_vol,
        realized_vol=req.realized_vol,
        contracts=req.contracts,
        seed=req.seed,
    )
    risk = PortfolioRiskEngine(confidence_level=0.99)
    g = CPP_ENGINE.black_scholes_greeks(req.spot0, req.spot0, 30.0 / 252.0, 0.045, req.implied_vol, True)
    mult = -100.0 * req.contracts if req.implied_vol >= req.realized_vol else 100.0 * req.contracts
    res["stress_scenarios"] = risk.stress_test_scenarios(
        net_delta=0.0,
        net_gamma=g.gamma * mult,
        net_vega=g.vega * mult,
        spot=req.spot0,
        iv=req.implied_vol,
    )
    return res


@app.get("/api/oms/blotter")
def get_oms_blotter():
    return OMS_ENGINE.get_blotter()


@app.get("/api/oms/alpaca")
def get_alpaca_account():
    return OMS_ENGINE.get_alpaca_paper_account()


@app.post("/api/oms/order", dependencies=[Depends(require_admin_token)])
def submit_oms_order(req: OrderRequest):
    return OMS_ENGINE.submit_order(
        symbol=req.symbol,
        side=req.side,
        quantity=req.quantity,
        spot_price=req.spot_price,
        limit_price=req.limit_price,
        stop_loss=req.stop_loss,
        pt1=req.pt1,
        pt2=req.pt2,
        algo=req.algo,
        slices=req.slices,
        route_to_alpaca=getattr(req, "route_to_alpaca", False),
    )


@app.post("/api/oms/killswitch", dependencies=[Depends(require_admin_token)])
def toggle_oms_killswitch(req: KillSwitchRequest):
    return OMS_ENGINE.toggle_kill_switch(req.active)


class PayoffRequest(BaseModel):
    spot: float = Field(100.0, gt=0)
    iv: float = Field(0.25, gt=0.01, le=2.5)
    rate: float = Field(0.045, ge=-0.05, le=0.25)
    days_to_expiry: int = Field(30, ge=2, le=365)
    strategy: str = "iron_condor"


@app.get("/api/gex/{symbol}")
def get_dealer_gex(symbol: str, prefer_live: bool = True):
    return compute_dealer_gex_and_skew(symbol=symbol, prefer_live=prefer_live)


@app.post("/api/payoff/heatmap")
def get_payoff_heatmap(req: PayoffRequest):
    return compute_strategy_payoff_heatmap(
        spot=req.spot, iv=req.iv, rate=req.rate, days_to_expiry=req.days_to_expiry, strategy=req.strategy
    )


@app.get("/api/candles/{symbol}")
def get_candles_and_ml(symbol: str, prefer_live: bool = True):
    return get_candlestick_and_ridge_alpha(symbol=symbol, prefer_live=prefer_live)


@app.get("/api/fundamentals/{symbol}")
def get_symbol_fundamentals(symbol: str):
    return get_fundamentals_and_sec_filings(symbol=symbol)


@app.get("/api/statarb/scan")
def get_stat_arb_scan(prefer_live: bool = True):
    return scan_stat_arb_pairs(prefer_live=prefer_live)


class PairRequest(BaseModel):
    sym_a: str
    sym_b: str
    prefer_live: bool = True


@app.post("/api/statarb/pair")
def analyze_custom_pair(req: PairRequest):
    return analyze_cointegrated_pair(req.sym_a, req.sym_b, sector="Custom US Pair", prefer_live=req.prefer_live)


@app.get("/api/sectors/rotation")
def get_sectors_rotation(prefer_live: bool = True):
    return get_sector_rotation_heatmap(prefer_live=prefer_live)


@app.get("/api/risk/live-book")
def get_live_book_risk_api(prefer_live: bool = True):
    return compute_live_book_risk(prefer_live=prefer_live)


@app.get("/api/watchlists")
def list_user_watchlists():
    return WATCHLIST_ENGINE.list_watchlists()


class WatchlistItemRequest(BaseModel):
    name: str
    symbol: str


@app.post("/api/watchlists/add", dependencies=[Depends(require_admin_token)])
def add_watchlist_symbol(req: WatchlistItemRequest):
    return WATCHLIST_ENGINE.add_symbol(req.name, req.symbol)


@app.post("/api/watchlists/remove", dependencies=[Depends(require_admin_token)])
def remove_watchlist_symbol(req: WatchlistItemRequest):
    return WATCHLIST_ENGINE.remove_symbol(req.name, req.symbol)


class AlertDispatchRequest(BaseModel):
    webhook_url: str = ""
    prefer_live: bool = True
    top_n: int = 4


@app.post("/api/alerts/dispatch", dependencies=[Depends(require_admin_token)])
def dispatch_alerts(req: AlertDispatchRequest):
    return WATCHLIST_ENGINE.dispatch_alpha_briefing(
        webhook_url=req.webhook_url, prefer_live=req.prefer_live, top_n=req.top_n
    )


@app.get("/api/intraday/{symbol}")
def get_intraday_microstructure(symbol: str):
    return INSTITUTIONAL_FEEDS.get_intraday_vwap_orb(symbol)


@app.get("/api/ensemble/macro-gate")
def get_macro_regime_gate(prefer_live: bool = True):
    return evaluate_macro_regime_gate(prefer_live=prefer_live)


@app.get("/api/ensemble/macro-5d")
def get_macro_gated_ensemble(prefer_live: bool = True):
    return run_macro_gated_5d_ensemble(prefer_live=prefer_live)


@app.get("/api/oms/journal")
def get_oms_realized_journal():
    return get_realized_trade_journal()


@app.get("/api/autopilot/status")
def get_autopilot_status():
    return AUTOPILOT_ENGINE.status()


class AutopilotToggleRequest(BaseModel):
    armed: bool


@app.post("/api/autopilot/toggle", dependencies=[Depends(require_admin_token)])
def toggle_autopilot(req: AutopilotToggleRequest):
    return AUTOPILOT_ENGINE.set_armed(req.armed)


class AutopilotRunRequest(BaseModel):
    dry_run: bool = True
    prefer_live: bool = True
    webhook_url: str = ""


@app.post("/api/autopilot/run", dependencies=[Depends(require_admin_token)])
def run_autopilot(req: AutopilotRunRequest):
    return AUTOPILOT_ENGINE.run_cycle(
        dry_run=req.dry_run, prefer_live=req.prefer_live, webhook_url=req.webhook_url
    )


@app.get("/api/frontier/rmt")
def get_frontier_rmt(prefer_live: bool = True):
    return _ttl_cached(f"rmt:{prefer_live}", 300.0, lambda: compute_rmt_marchenko_pastur_and_mst(prefer_live=prefer_live))


@app.get("/api/frontier/hmm/{symbol}")
def get_frontier_hmm(symbol: str, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(f"hmm:{sym}:{prefer_live}", 180.0, lambda: fit_3state_gaussian_hmm(symbol=sym, prefer_live=prefer_live))


@app.get("/api/frontier/conformal/{symbol}")
def get_frontier_conformal(symbol: str, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(f"conf:{sym}:{prefer_live}", 180.0, lambda: compute_conformal_sl_pt(symbol=sym, prefer_live=prefer_live))


class AlmgrenChrissRequest(BaseModel):
    total_shares: int = Field(50000, ge=100)
    spot: float = Field(150.0, gt=0)
    daily_vol: float = Field(0.022, gt=0.001, le=0.25)
    risk_aversion_lambda: float = Field(2e-6, gt=0)


@app.post("/api/frontier/almgren-chriss")
def get_almgren_chriss(req: AlmgrenChrissRequest):
    return compute_almgren_chriss_schedule(
        total_shares=req.total_shares,
        spot=req.spot,
        daily_vol=req.daily_vol,
        risk_aversion_lambda=req.risk_aversion_lambda,
    )


@app.get("/api/frontier/tail-pdf")
def get_tail_pdf(spot: float = 100.0, maturity: float = 0.25):
    return _ttl_cached(
        f"tail_pdf:{round(spot,2)}:{round(maturity,3)}",
        600.0,
        lambda: compute_breeden_litzenberger_tail_pdf(spot=spot, maturity=maturity),
    )


@app.get("/api/frontier/deep-hedging")
def get_deep_hedging(tx_cost_bps: float = 10.0):
    return _ttl_cached(
        f"deep_hedge:{round(tx_cost_bps,2)}",
        600.0,
        lambda: run_deep_hedging_cvar_benchmark(tx_cost_bps=tx_cost_bps),
    )


@app.get("/api/ml/v8/meta-label/{symbol}")
def get_v8_meta_label(symbol: str, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(
        f"v8_meta:{sym}:{prefer_live}",
        180.0,
        lambda: compute_triple_barrier_meta_labeling(symbol=sym, prefer_live=prefer_live),
    )


@app.get("/api/ml/v8/cpcv/{symbol}")
def get_v8_cpcv(symbol: str, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(
        f"v8_cpcv:{sym}:{prefer_live}",
        300.0,
        lambda: run_cpcv_dsr_pbo(symbol=sym, prefer_live=prefer_live),
    )


@app.get("/api/ml/v8/factors")
def get_v8_factors(prefer_live: bool = True):
    return _ttl_cached(
        f"v8_factors:{prefer_live}",
        300.0,
        lambda: compute_cross_sectional_7factor_neutralizer(prefer_live=prefer_live),
    )


@app.get("/api/microstructure/v9/l2-ofi")
def get_v9_l2_ofi():
    return _ttl_cached("v9_l2_ofi", 5.0, compute_live_l2_ofi_and_microprice)


@app.get("/api/microstructure/v9/vpin-hawkes/{symbol}")
def get_v9_vpin_hawkes(symbol: str, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(
        f"v9_vpin:{sym}:{prefer_live}",
        180.0,
        lambda: compute_vpin_kyle_and_hawkes(symbol=sym, prefer_live=prefer_live),
    )


class AvellanedaStoikovRequest(BaseModel):
    spot: float = Field(150.0, gt=0)
    daily_vol: float = Field(0.022, gt=0.001, le=0.25)
    risk_aversion_gamma: float = Field(0.15, gt=0.001, le=5.0)
    order_intensity_kappa: float = Field(1.5, gt=0.05, le=20.0)
    order_shares: int = Field(25000, ge=100)


@app.post("/api/microstructure/v9/avellaneda-stoikov")
def post_v9_avellaneda_stoikov(req: AvellanedaStoikovRequest):
    return compute_avellaneda_stoikov_and_propagator(
        spot=req.spot,
        daily_vol=req.daily_vol,
        risk_aversion_gamma=req.risk_aversion_gamma,
        order_intensity_kappa=req.order_intensity_kappa,
        order_shares=req.order_shares,
    )


@app.get("/api/microstructure/v9/tca")
def get_v9_tca():
    return _ttl_cached("v9_tca", 15.0, compute_live_tca_tearsheet)


@app.get("/api/derivatives/v10/essvi-bates/{symbol}")
def get_v10_essvi_bates(symbol: str, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(
        f"v10_essvi:{sym}:{prefer_live}",
        240.0,
        lambda: compute_essvi_and_bates_svj(symbol=sym, prefer_live=prefer_live),
    )


@app.get("/api/derivatives/v10/yield-curve")
def get_v10_yield_curve():
    return _ttl_cached("v10_yc", 300.0, compute_bootstrapped_yield_curve)


@app.get("/api/derivatives/v10/path-signatures")
def get_v10_path_signatures(prefer_live: bool = True):
    return _ttl_cached(
        f"v10_sigs:{prefer_live}",
        240.0,
        lambda: compute_path_signature_lead_lag(prefer_live=prefer_live),
    )


@app.get("/api/derivatives/v10/dispersion")
def get_v10_dispersion(prefer_live: bool = True):
    res = _ttl_cached(
        f"v10_disp:{prefer_live}",
        240.0,
        lambda: compute_variance_swap_and_dispersion(prefer_live=prefer_live),
    )
    gc.collect()
    return res


@app.get("/api/altdata/v11/sec-uoa/{symbol}")
def get_v11_sec_uoa(symbol: str, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(
        f"v11_sec_uoa:{sym}:{prefer_live}",
        240.0,
        lambda: analyze_sec_altdata_and_uoa(symbol=sym, prefer_live=prefer_live),
    )


@app.get("/api/altdata/v11/hrp-bl")
def get_v11_hrp_bl(prefer_live: bool = True):
    return _ttl_cached(
        f"v11_hrp_bl:{prefer_live}",
        300.0,
        lambda: compute_hrp_and_black_litterman(prefer_live=prefer_live),
    )


@app.get("/api/altdata/v11/crisis-replay")
def get_v11_crisis_replay(portfolio_value: float = 1_000_000.0, prefer_live: bool = True):
    return _ttl_cached(
        f"v11_crisis:{round(portfolio_value,0)}:{prefer_live}",
        300.0,
        lambda: run_historical_crisis_replay(portfolio_value=portfolio_value, prefer_live=prefer_live),
    )


class FirewallValidateRequest(BaseModel):
    symbol: str = "SPY"
    side: str = "BUY"
    qty: int = Field(100, ge=1)
    limit_price: float = Field(500.0, gt=0)
    ref_price: float = Field(500.0, gt=0)
    nav: float = Field(1_000_000.0, gt=0)


@app.post("/api/v12/firewall/validate")
def post_v12_firewall_validate(req: FirewallValidateRequest):
    return FIREWALL_V12.validate_order(
        symbol=req.symbol,
        side=req.side,
        qty=req.qty,
        limit_price=req.limit_price,
        ref_price=req.ref_price,
        nav=req.nav,
    )


@app.get("/api/v12/firewall/status")
def get_v12_firewall_status():
    return FIREWALL_V12.get_status()


@app.get("/api/v12/mlops/drift/{symbol}")
def get_v12_mlops_drift(symbol: str, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(
        f"v12_drift:{sym}:{prefer_live}",
        240.0,
        lambda: compute_model_drift_monitor(symbol=sym, prefer_live=prefer_live),
    )


class StrategyBuilderRequest(BaseModel):
    symbol: str = "SPY"
    preset: str = "IRON_CONDOR"
    spot: Optional[float] = None
    iv: float = Field(0.22, gt=0.02, le=2.0)
    days_to_exp: int = Field(30, ge=1, le=365)
    custom_legs: Optional[list[dict]] = None


@app.post("/api/v12/options/strategy-builder")
def post_v12_strategy_builder(req: StrategyBuilderRequest):
    return evaluate_multileg_strategy(
        symbol=req.symbol,
        preset=req.preset,
        spot=req.spot,
        iv=req.iv,
        days_to_exp=req.days_to_exp,
        custom_legs=req.custom_legs,
    )


@app.get("/api/v12/tearsheet/{symbol}", response_class=HTMLResponse)
def get_v12_tearsheet(symbol: str, prefer_live: bool = True):
    sym = symbol.strip().upper()
    html_doc = _ttl_cached(
        f"v12_tearsheet:{sym}:{prefer_live}",
        240.0,
        lambda: generate_institutional_tearsheet_html(symbol=sym, prefer_live=prefer_live),
    )
    return HTMLResponse(content=html_doc)


@app.get("/api/v13/cio-conviction/{symbol}")
def get_v13_cio_conviction(symbol: str, capital: float = 1_000_000.0, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(
        f"v13_cio:{sym}:{round(capital,0)}:{prefer_live}",
        180.0,
        lambda: compute_cio_unified_conviction(symbol=sym, capital=capital, prefer_live=prefer_live),
    )


@app.get("/api/v13/cio-scan")
def get_v13_cio_scan(prefer_live: bool = True):
    return _ttl_cached(
        f"v13_cio_scan:{prefer_live}",
        240.0,
        lambda: scan_top_cio_convictions(prefer_live=prefer_live),
    )


@app.get("/api/v13/friction-backtest/{symbol}")
def get_v13_friction_backtest(symbol: str, capital: float = 1_000_000.0, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(
        f"v13_fbt:{sym}:{round(capital,0)}:{prefer_live}",
        240.0,
        lambda: run_friction_event_backtest(symbol=sym, initial_capital=capital, prefer_live=prefer_live),
    )


@app.get("/api/v14/shadow-leaderboard")
def get_v14_shadow_leaderboard(prefer_live: bool = True):
    return _ttl_cached(
        f"v14_shadow:{prefer_live}",
        300.0,
        lambda: compute_shadow_ab_leaderboard(prefer_live=prefer_live),
    )


@app.get("/api/v14/cross-asset-macro")
def get_v14_cross_asset_macro(target_vol_pct: float = 10.0, prefer_live: bool = True):
    return _ttl_cached(
        f"v14_macro:{round(target_vol_pct,1)}:{prefer_live}",
        300.0,
        lambda: compute_cross_asset_macro_parity(target_vol_pct=target_vol_pct, prefer_live=prefer_live),
    )


@app.post("/api/v14/lake/record/{symbol}", dependencies=[Depends(require_admin_token)])
def post_v14_record_snapshot(symbol: str, prefer_live: bool = True):
    t = compute_cio_unified_conviction(symbol=symbol, prefer_live=prefer_live)
    return SIGNAL_LAKE_V14.record_snapshot(
        symbol=t["symbol"],
        spot=t["spot"],
        verdict=t["verdict"],
        score=t["unified_conviction_score"],
        meta_win_prob=t["meta_win_prob_pct"],
        gates_passed=t["gates_passed"],
    )


@app.get("/api/v15/pead/{symbol}")
def get_v15_pead(symbol: str, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(
        f"v15_pead:{sym}:{prefer_live}",
        300.0,
        lambda: analyze_earnings_pead_and_iv_crush(symbol=sym, prefer_live=prefer_live),
    )


@app.get("/api/v15/pead-scan")
def get_v15_pead_scan(prefer_live: bool = True):
    return _ttl_cached(
        f"v15_pead_scan:{prefer_live}",
        300.0,
        lambda: scan_pead_and_iv_crush_universe(prefer_live=prefer_live),
    )


@app.get("/api/v16/earnings/calendar")
def get_v16_earnings_calendar(days_ahead: int = 7, prefer_live: bool = True):
    return _ttl_cached(
        f"v16_ecal:{days_ahead}:{prefer_live}",
        300.0,
        lambda: get_upcoming_earnings_calendar(days_ahead=days_ahead, prefer_live=prefer_live),
    )


@app.get("/api/v16/earnings/predict/{symbol}")
def get_v16_earnings_predict(symbol: str, capital: float = 100_000.0, risk_pct: float = 1.0, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(
        f"v16_epred:{sym}:{round(capital,0)}:{round(risk_pct,2)}:{prefer_live}",
        180.0,
        lambda: predict_post_earnings_and_1dte_otm(symbol=sym, capital=capital, risk_pct=risk_pct, prefer_live=prefer_live),
    )


@app.get("/api/v16/scheduler/status")
def get_v16_scheduler_status():
    return SCHEDULER_V16.get_status()


class SchedulerRunRequest(BaseModel):
    prefer_live: bool = True
    webhook_url: str = ""


@app.post("/api/v16/scheduler/run-now", dependencies=[Depends(require_admin_token)])
def post_v16_scheduler_run(req: SchedulerRunRequest):
    return SCHEDULER_V16.run_scheduled_cycle(prefer_live=req.prefer_live, webhook_url=req.webhook_url)


@app.get("/api/v16/lake/realized-ic")
def get_v16_realized_ic(prefer_live: bool = True):
    return SCHEDULER_V16.compute_realized_forward_ic(prefer_live=prefer_live)


class OptionsOrderV17Request(BaseModel):
    underlying: str = "MU"
    option_type: str = "CALL"
    strike: float = Field(100.0, gt=0)
    contracts: int = Field(1, ge=1, le=500)
    limit_price: float = Field(2.5, gt=0)
    structure: str = "1DTE_OTM_SINGLE"
    side: str = "BUY"
    expiry_date: str = ""
    route_to_alpaca: bool = False


@app.post("/api/v17/options/order", dependencies=[Depends(require_admin_token)])
def post_v17_options_order(req: OptionsOrderV17Request):
    return OPTIONS_OMS_V17.submit_options_order(
        underlying=req.underlying,
        option_type=req.option_type,
        strike=req.strike,
        contracts=req.contracts,
        limit_price=req.limit_price,
        structure=req.structure,
        side=req.side,
        route_to_alpaca=req.route_to_alpaca,
        expiry_date=req.expiry_date,
    )


@app.get("/api/v17/options/blotter")
def get_v17_options_blotter(limit: int = 15):
    return {"orders": OPTIONS_OMS_V17.get_blotter(limit=limit)}


class EarningsAlertRequest(BaseModel):
    webhook_url: str = ""
    prefer_live: bool = True
    top_n: int = Field(3, ge=1, le=6)


@app.post("/api/v17/earnings/dispatch-alert", dependencies=[Depends(require_admin_token)])
def post_v17_earnings_alert(req: EarningsAlertRequest):
    return dispatch_t1_earnings_alert(
        webhook_url=req.webhook_url,
        prefer_live=req.prefer_live,
        top_n=req.top_n,
    )


@app.get("/api/v18/earnings/intel/{symbol}")
def get_v18_earnings_intel(symbol: str, capital: float = 100_000.0, risk_pct: float = 1.0, prefer_live: bool = True):
    sym = symbol.strip().upper()
    res = _ttl_cached(
        f"v16_epred:{sym}:{round(capital,0)}:{round(risk_pct,2)}:{prefer_live}",
        180.0,
        lambda: predict_post_earnings_and_1dte_otm(symbol=sym, capital=capital, risk_pct=risk_pct, prefer_live=prefer_live),
    )
    if prefer_live:
        try:
            log_earnings_t1_to_vault(res)
        except Exception:
            pass
    return res


@app.get("/api/v18/earnings/scan")
def get_v18_earnings_scan(capital: float = 100_000.0, risk_pct: float = 1.0, prefer_live: bool = True):
    return _ttl_cached(
        f"v18_escan:{round(capital,0)}:{round(risk_pct,2)}:{prefer_live}",
        240.0,
        lambda: scan_t1_earnings_universe_v18(capital=capital, risk_pct=risk_pct, prefer_live=prefer_live),
    )


@app.get("/api/v18/meta-alpha/forecast/{symbol}")
def get_v18_meta_alpha_forecast(symbol: str, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(
        f"v18_kalman_stack:{sym}:{prefer_live}",
        240.0,
        lambda: compute_kalman_stacking_forecast(symbol=sym, prefer_live=prefer_live),
    )


@app.get("/api/v18/forensic/quality/{symbol}")
def get_v18_forensic_quality(symbol: str, prefer_live: bool = True):
    sym = symbol.strip().upper()
    return _ttl_cached(
        f"v18_forensic:{sym}:{prefer_live}",
        300.0,
        lambda: compute_forensic_accounting_and_quality(symbol=sym, prefer_live=prefer_live),
    )


@app.get("/api/v18/portfolio/kelly-cvar")
def get_v18_kelly_cvar_allocator(capital: float = 1_000_000.0, kelly_fraction: float = 0.35, prefer_live: bool = True):
    return _ttl_cached(
        f"v18_kelly:{round(capital,0)}:{round(kelly_fraction,2)}:{prefer_live}",
        300.0,
        lambda: compute_dynamic_kelly_cvar_allocator(capital=capital, kelly_fraction=kelly_fraction, prefer_live=prefer_live),
    )


@app.get("/api/v18/system/audit")
def get_v18_system_audit(prefer_live: bool = True):
    return _ttl_cached(
        f"v18_audit:{prefer_live}",
        120.0,
        lambda: audit_platform_live_provenance(prefer_live=prefer_live),
    )


# ── v19.0 CLOSED-LOOP EARNINGS AUTO-GRADER & MULTI-LEG OPTIONS OMS ──────────


class OptionLegV19Model(BaseModel):
    side: str = "BUY"
    option_type: str = "CALL"
    strike: float = Field(..., gt=0)
    ratio: int = Field(1, ge=1, le=20)
    entry_price: float = Field(0.5, gt=0)
    expiry_date: str = ""


class MultiLegOptionsOrderV19Request(BaseModel):
    underlying: str = "MU"
    structure: str = "1DTE_DEBIT_SPREAD"
    legs: list[OptionLegV19Model]
    contracts: int = Field(1, ge=1, le=500)
    net_limit_price: Optional[float] = None
    net_type: str = "DEBIT"
    expiry_date: str = ""
    route_to_alpaca: bool = False


@app.post("/api/v19/options/multileg-order", dependencies=[Depends(require_admin_token)])
def post_v19_multileg_options_order(req: MultiLegOptionsOrderV19Request):
    return OPTIONS_OMS_V17.submit_multileg_options_order(
        underlying=req.underlying,
        structure=req.structure,
        legs=[lg.model_dump() for lg in req.legs],
        contracts=req.contracts,
        net_limit_price=req.net_limit_price,
        net_type=req.net_type,
        expiry_date=req.expiry_date,
        route_to_alpaca=req.route_to_alpaca,
    )


@app.get("/api/v19/options/blotter-mtm")
def get_v19_options_blotter_mtm(limit: int = 15, prefer_live: bool = True):
    return OPTIONS_OMS_V17.mark_blotter_to_market(limit=limit, prefer_live=prefer_live)


class RecordT1PredictionRequest(BaseModel):
    symbol: str = "MU"
    report_date: str = ""
    capital: float = 100_000.0
    risk_pct: float = 1.0
    prefer_live: bool = True


@app.post("/api/v19/earnings/record-t1", dependencies=[Depends(require_admin_token)])
def post_v19_record_t1_prediction(req: RecordT1PredictionRequest):
    pred = predict_post_earnings_and_1dte_otm(
        symbol=req.symbol,
        capital=req.capital,
        risk_pct=req.risk_pct,
        prefer_live=req.prefer_live,
    )
    rec = CLOSED_LOOP_GRADER_V19.record_t1_prediction(pred, report_date=req.report_date)
    try:
        log_earnings_t1_to_vault(pred)
    except Exception:
        pass
    return {"recorded": rec, "play_callout": pred["play_callout"]}


@app.get("/api/v19/earnings/grader/status")
def get_v19_earnings_grader_status(limit: int = 20, prefer_live: bool = True):
    return CLOSED_LOOP_GRADER_V19.get_grader_dashboard(limit=limit, prefer_live=prefer_live)


class GraderRunRequest(BaseModel):
    prefer_live: bool = True


@app.post("/api/v19/earnings/grader/run-now", dependencies=[Depends(require_admin_token)])
def post_v19_earnings_grader_run(req: GraderRunRequest):
    return CLOSED_LOOP_GRADER_V19.run_t_plus_1_auto_grader(prefer_live=req.prefer_live)


@app.get("/api/v19/earnings/pillar-weights")
def get_v19_bayesian_pillar_weights():
    return {"weights": CLOSED_LOOP_GRADER_V19.get_pillar_weights_table()}


# ── v19.5 INTRADAY 0DTE/1DTE DEALER CHARM, VANNA, VOMMA & SPEED DESK ────────


@app.get("/api/v19/zerodte/{symbol}")
def get_v19_intraday_zerodte(
    symbol: str,
    capital: float = 100_000.0,
    risk_pct: float = 0.5,
    hours_to_close: float = 3.5,
    prefer_live: bool = True,
):
    sym = symbol.strip().upper()
    res = _ttl_cached(
        f"v19_0dte:{sym}:{round(capital,0)}:{round(risk_pct,2)}:{round(hours_to_close,1)}:{prefer_live}",
        90.0,
        lambda: analyze_intraday_0dte_and_dealer_flows(
            symbol=sym,
            capital=capital,
            risk_pct=risk_pct,
            hours_to_close=hours_to_close,
            prefer_live=prefer_live,
        ),
    )
    if prefer_live:
        try:
            log_intraday_0dte_to_vault(res)
        except Exception:
            pass
    return res


# ── v20.0 SEASON-WIDE 25-TICKER PURGED EARNINGS PORTFOLIO BACKTESTER ────────


@app.get("/api/v20/earnings/season-backtest")
def get_v20_season_earnings_backtest(
    starting_capital: float = 100_000.0,
    risk_pct_per_trade: float = 1.0,
    min_conviction_threshold: float = 14.0,
    max_priced_in_ceiling: float = 70.0,
    prefer_live: bool = True,
):
    return run_season_wide_earnings_backtest_v20(
        starting_capital=starting_capital,
        risk_pct_per_trade=risk_pct_per_trade,
        min_conviction_threshold=min_conviction_threshold,
        max_priced_in_ceiling=max_priced_in_ceiling,
        prefer_live=prefer_live,
    )


@app.get("/api/v20/auth/status")
@app.get("/api/auth/status")
def get_v20_auth_status():
    return {
        "admin_token_required": bool(_configured_admin_token()),
        "accepted_headers": ["X-Admin-Token", "Authorization: Bearer <token>"],
        "protected_scopes": [
            "oms_orders_and_killswitch",
            "options_single_and_multileg_oms",
            "autopilot_and_scheduler_triggers",
            "webhook_alert_dispatch",
            "signal_lake_vault_and_grader_mutations",
        ],
    }


# ── TOP-5 BEST-OF-BEST OTM SIGNALS, PERSISTENT SIGNAL VAULT, SEC 8-K & T+1 AUTO-EXIT ──


@app.get("/api/signals/top5")
def get_top5_best_signals(
    capital: float = 100_000.0,
    risk_pct: float = 1.0,
    universe_mode: str = "all_potential",
    prefer_live: bool = True,
):
    return compute_top5_best_of_best_signals(
        capital=capital,
        risk_pct=risk_pct,
        universe_mode=universe_mode,
        prefer_live=prefer_live,
    )


@app.get("/api/signals/vault")
def get_stored_signals_vault(
    source_desk: str = "ALL",
    status: str = "ALL",
    tier: str = "ALL",
    limit: int = 80,
    refresh_mtm: bool = True,
    prefer_live: bool = True,
):
    return SIGNAL_VAULT.list_signals(
        source_desk=source_desk,
        status=status,
        tier=tier,
        limit=min(250, max(1, limit)),
        refresh_mtm=refresh_mtm,
        prefer_live=prefer_live,
    )


class SignalVaultRecordRequest(BaseModel):
    symbol: str
    option_type: str = "CALL"
    otm_strike: float = Field(..., gt=0)
    expiry_date: str = ""
    dte_days: int = 21
    option_entry_premium: float = Field(1.5, gt=0)
    spot_at_signal: float = Field(100.0, gt=0)
    conviction_score: float = 75.0
    win_prob_pct: float = 60.0
    source_desk: str = "MANUAL_DESK"
    rationale: str = "Operator saved institutional option setup."


@app.post("/api/signals/vault/record", dependencies=[Depends(require_admin_token)])
def post_record_signal_vault(req: SignalVaultRecordRequest):
    return SIGNAL_VAULT.record_signal(req.model_dump())


@app.get("/api/catalysts/sec-8k-live")
def get_live_sec_8k_catalysts(
    limit: int = 8,
    capital: float = 100_000.0,
    risk_pct: float = 1.0,
    prefer_live: bool = True,
):
    return _ttl_cached(
        f"sec_8k_live:{limit}:{round(capital)}:{round(risk_pct,2)}:{prefer_live}",
        180.0,
        lambda: scan_live_sec_8k_and_pead_catalysts(
            limit=limit,
            capital=capital,
            risk_pct=risk_pct,
            prefer_live=prefer_live,
        ),
    )


class OptionsAutoExitRequest(BaseModel):
    force_close_event_plays: bool = False
    profit_take_roi_pct: float = 45.0
    stop_loss_roi_pct: float = -45.0
    prefer_live: bool = True
    route_to_alpaca: bool = False


@app.post("/api/options/auto-exit/run", dependencies=[Depends(require_admin_token)])
def post_run_options_auto_exit(req: OptionsAutoExitRequest):
    return OPTIONS_OMS_V17.close_due_and_t1_positions(
        force_close_event_plays=req.force_close_event_plays,
        profit_take_roi_pct=req.profit_take_roi_pct,
        stop_loss_roi_pct=req.stop_loss_roi_pct,
        prefer_live=req.prefer_live,
        route_to_alpaca=req.route_to_alpaca,
    )


@app.get("/api/options/closed-ledger")
def get_options_closed_ledger(limit: int = 30):
    return OPTIONS_OMS_V17.get_closed_positions_ledger(limit=limit)


@app.get("/api/discovery/breakouts")
def get_dynamic_market_breakouts(
    limit: int = 10,
    capital: float = 100_000.0,
    risk_pct: float = 1.0,
    prefer_live: bool = True,
):
    return discover_dynamic_market_breakouts_and_upgrades(
        limit=min(30, max(1, limit)),
        capital=capital,
        risk_pct=risk_pct,
        prefer_live=prefer_live,
        log_to_vault=prefer_live,
    )


@app.get("/api/signals/vault/attribution")
def get_signal_vault_attribution(
    starting_capital: float = 100_000.0,
    risk_pct_per_signal: float = 1.0,
    prefer_live: bool = True,
):
    return SIGNAL_VAULT.compute_performance_attribution(
        starting_capital=starting_capital,
        risk_pct_per_signal=risk_pct_per_signal,
        prefer_live=prefer_live,
    )


@app.get("/api/signals/vault/export.csv")
def export_signal_vault_csv(
    source_desk: str = "ALL",
    status: str = "ALL",
    tier: str = "ALL",
    limit: int = 250,
    prefer_live: bool = True,
):
    csv_body = SIGNAL_VAULT.export_signals_csv(
        source_desk=source_desk,
        status=status,
        tier=tier,
        limit=min(500, max(1, limit)),
        prefer_live=prefer_live,
    )
    return PlainTextResponse(
        content=csv_body,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="arbitragefree_signal_vault.csv"'},
    )


class Top5AlertDispatchRequest(BaseModel):
    webhook_url: str = ""
    capital: float = 100_000.0
    risk_pct: float = 1.0
    prefer_live: bool = True


@app.post("/api/signals/top5/dispatch-alert", dependencies=[Depends(require_admin_token)])
def post_dispatch_morning_top5_alert(req: Top5AlertDispatchRequest):
    return dispatch_morning_top5_options_alert(
        webhook_url=req.webhook_url,
        capital=req.capital,
        risk_pct=req.risk_pct,
        prefer_live=req.prefer_live,
    )


@app.get("/api/options/book-greeks")
def get_options_book_greeks_and_rolls(
    nav: float = 100_000.0,
    include_equity_oms: bool = True,
    prefer_live: bool = True,
):
    return OPTIONS_OMS_V17.compute_book_greeks_and_roll_advisor(
        nav=nav,
        include_equity_oms=include_equity_oms,
        prefer_live=prefer_live,
    )


class OptionRollRequest(BaseModel):
    order_id: int = Field(..., ge=1)
    route_to_alpaca: bool = False
    prefer_live: bool = True


@app.post("/api/options/roll", dependencies=[Depends(require_admin_token)])
def post_execute_option_roll(req: OptionRollRequest):
    try:
        return OPTIONS_OMS_V17.execute_option_roll(
            order_id=req.order_id,
            route_to_alpaca=req.route_to_alpaca,
            prefer_live=req.prefer_live,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


# ── CLEAN VERSION-FREE SEMANTIC DOMAIN ROUTE ALIASES ─────────────────────────
app.add_api_route("/api/executive/conviction/{symbol}", get_v13_cio_conviction, methods=["GET"])
app.add_api_route("/api/executive/scan", get_v13_cio_scan, methods=["GET"])
app.add_api_route("/api/tearsheet/{symbol}", get_v12_tearsheet, methods=["GET"], response_class=HTMLResponse)
app.add_api_route("/api/earnings/calendar", get_v16_earnings_calendar, methods=["GET"])
app.add_api_route("/api/earnings/intel/{symbol}", get_v18_earnings_intel, methods=["GET"])
app.add_api_route("/api/earnings/scan", get_v18_earnings_scan, methods=["GET"])
app.add_api_route("/api/earnings/grader/status", get_v19_earnings_grader_status, methods=["GET"])
app.add_api_route("/api/earnings/season-backtest", get_v20_season_earnings_backtest, methods=["GET"])
app.add_api_route("/api/forecast/horizon/{symbol}", get_v18_meta_alpha_forecast, methods=["GET"])
app.add_api_route("/api/forensics/quality/{symbol}", get_v18_forensic_quality, methods=["GET"])
app.add_api_route("/api/portfolio/kelly-cvar", get_v18_kelly_cvar_allocator, methods=["GET"])
app.add_api_route("/api/zerodte/{symbol}", get_v19_intraday_zerodte, methods=["GET"])
app.add_api_route("/api/options/blotter-mtm", get_v19_options_blotter_mtm, methods=["GET"])
app.add_api_route(
    "/api/options/order",
    post_v17_options_order,
    methods=["POST"],
    dependencies=[Depends(require_admin_token)],
)
app.add_api_route(
    "/api/options/multileg-order",
    post_v19_multileg_options_order,
    methods=["POST"],
    dependencies=[Depends(require_admin_token)],
)
app.add_api_route("/api/system/audit", get_v18_system_audit, methods=["GET"])


class StreamSubscribeRequest(BaseModel):
    symbols: list[str] = Field(default_factory=list)


@app.get("/api/stream/snapshot")
def get_realtime_stream_snapshot(prefer_live: bool = True):
    return LIVE_STREAM_HUB.get_snapshot(prefer_live=prefer_live)


@app.post("/api/stream/subscribe")
def post_realtime_stream_subscribe(req: StreamSubscribeRequest):
    tracked = LIVE_STREAM_HUB.subscribe_symbols(req.symbols)
    return {"status": "SUBSCRIBED", "tracked_count": len(tracked), "tracked_symbols": tracked}


@app.websocket("/ws/stream")
async def live_telemetry_websocket(ws: WebSocket):
    """
    Real-Time 1-Second (`1 Hz`) Multi-Feed Fan-Out WebSocket:
      - Streams live US equity/ETF ticks (Alpaca IEX WS + Finnhub WS + 42-symbol batch snapshots),
      - Sub-millisecond C++17 `quant_math` live option contract marks & ROI % across Top-5, Signal Vault & OMS,
      - 24/7 Coinbase/Kraken L2 orderbooks, and 1-second Position Guardian flash alerts.
      - Accepts client messages `{"action": "subscribe", "symbols": ["NVDA", "SMCI"]}`.
    """
    await ws.accept()
    await LIVE_STREAM_HUB.start()
    sub_q = LIVE_STREAM_HUB.register_subscriber()

    async def _client_reader():
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    payload = json.loads(raw)
                    if isinstance(payload, dict) and payload.get("action") == "subscribe":
                        syms = payload.get("symbols") or []
                        if isinstance(syms, list):
                            LIVE_STREAM_HUB.subscribe_symbols([str(x) for x in syms])
                except Exception:
                    pass
        except Exception:
            return

    reader_task = asyncio.create_task(_client_reader())
    try:
        initial = await asyncio.to_thread(LIVE_STREAM_HUB.get_snapshot, True)
        await ws.send_json(initial)
        while True:
            frame = await sub_q.get()
            await ws.send_json(frame)
    except WebSocketDisconnect:
        return
    except Exception:
        return
    finally:
        reader_task.cancel()
        LIVE_STREAM_HUB.unregister_subscriber(sub_q)


@app.get("/api/calibrate/sabr")
def calibrate_sabr_demo():
    strikes = np.linspace(85.0, 115.0, 11)
    maturities = np.full_like(strikes, 0.5)
    market_vols = 0.22 - 0.18 * np.log(strikes / 100.0) + 0.35 * (np.log(strikes / 100.0) ** 2)
    sv = StochasticVolatilityEngine(model_type="SABR")
    return sv.calibrate(strikes, maturities, market_vols, spot=100.0, rate=0.05)


# ── Self-Learning AI Lab ───────────────────────────────────────────────────────

class SelfImproveRunRequest(BaseModel):
    prefer_live: bool = True


class SelfImproveRollbackRequest(BaseModel):
    version: int = Field(..., ge=1)


@app.get("/api/self-improve/status")
def get_self_improve_status():
    return get_self_improvement_status()


@app.post("/api/self-improve/run", dependencies=[Depends(require_admin_token)])
async def post_self_improve_run(req: SelfImproveRunRequest | None = None):
    prefer_live = True if req is None else bool(req.prefer_live)
    return await asyncio.to_thread(run_self_improvement_cycle, prefer_live, "manual")


@app.post("/api/self-improve/rollback", dependencies=[Depends(require_admin_token)])
def post_self_improve_rollback(req: SelfImproveRollbackRequest):
    out = rollback_to_generation(req.version)
    if out.get("status") == "NOT_FOUND":
        raise HTTPException(status_code=404, detail=out["message"])
    return out


@app.get("/api/self-improve/research")
def get_self_improve_research(limit: int = 60):
    return SELF_IMPROVER.get_research_library(limit=min(200, max(1, limit)))


@app.get("/api/self-improve/history")
def get_self_improve_history(limit: int = 30):
    return {"generations": SELF_IMPROVER.get_history(limit=min(200, max(1, limit)))}


# ── Live Trading Operations: Position Guardian, Capital Governor, Alpaca Sync & State Vault ──

class GuardianScanRequest(BaseModel):
    prefer_live: bool = True
    auto_execute_oms_exits: bool = True
    webhook_url: str = ""


class AlpacaReconcileRequest(BaseModel):
    import_missing: bool = True


class StateSnapshotRestoreRequest(BaseModel):
    bundle: dict
    mode: str = "merge"


@app.get("/api/guardian/status")
def get_position_guardian_status(limit: int = 20):
    return POSITION_GUARDIAN.get_status(limit=min(100, max(1, limit)))


@app.post("/api/guardian/run", dependencies=[Depends(require_admin_token)])
async def post_position_guardian_run(req: GuardianScanRequest | None = None):
    prefer_live = True if req is None else bool(req.prefer_live)
    auto_exec = True if req is None else bool(req.auto_execute_oms_exits)
    hook = "" if req is None else str(req.webhook_url or "")
    return await asyncio.to_thread(
        POSITION_GUARDIAN.run_guardian_scan,
        prefer_live,
        auto_exec,
        hook,
    )


@app.get("/api/risk/capital-governor")
def get_capital_governor_status(base_capital: float = 100_000.0, base_risk_pct: float = 1.0):
    return compute_drawdown_capital_governor(
        base_capital=base_capital,
        base_risk_pct=base_risk_pct,
    )


@app.post("/api/oms/alpaca/reconcile", dependencies=[Depends(require_admin_token)])
async def post_alpaca_reconcile(req: AlpacaReconcileRequest | None = None):
    import_missing = True if req is None else bool(req.import_missing)
    return await asyncio.to_thread(reconcile_alpaca_paper_broker, import_missing)


@app.get("/api/state/snapshot/export", dependencies=[Depends(require_admin_token)])
def get_export_state_snapshot():
    return export_durable_state_snapshot()


@app.post("/api/state/snapshot/restore", dependencies=[Depends(require_admin_token)])
def post_restore_state_snapshot(req: StateSnapshotRestoreRequest):
    try:
        return restore_durable_state_snapshot(req.bundle, mode=req.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
