import math
import numpy as np
from src_python.live_market_data import MARKET_DATA_HUB
from src_python.oms_engine import OMS_ENGINE
from src_python.risk_management import PortfolioRiskEngine


SECTOR_ETFS = [
    {"symbol": "XLK", "name": "Technology", "group": "Cyclical"},
    {"symbol": "SMH", "name": "Semiconductors", "group": "Cyclical"},
    {"symbol": "XLF", "name": "Financials", "group": "Cyclical"},
    {"symbol": "XLE", "name": "Energy", "group": "Cyclical"},
    {"symbol": "XLI", "name": "Industrials", "group": "Cyclical"},
    {"symbol": "XLY", "name": "Consumer Disc.", "group": "Cyclical"},
    {"symbol": "XLV", "name": "Healthcare", "group": "Defensive"},
    {"symbol": "IWM", "name": "Small Caps (R2K)", "group": "Broad"},
    {"symbol": "TLT", "name": "20Y+ Treasuries", "group": "Fixed Income"},
    {"symbol": "HYG", "name": "High Yield Credit", "group": "Fixed Income"},
    {"symbol": "GLD", "name": "Gold Spot", "group": "Commodities"},
    {"symbol": "IBIT", "name": "Bitcoin Spot ETF", "group": "Digital Assets"},
]


def get_sector_rotation_heatmap(prefer_live: bool = True) -> dict:
    """
    Computes multi-asset sector rotation, relative strength vs. SPY, realized volatility,
    and institutional capital flow classification across 12 key US ETFs.
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    spy = MARKET_DATA_HUB.get_ohlcv("SPY", n_days=90)["close"]
    spy_ret_20 = (spy[-1] / spy[-21] - 1.0) * 100.0 if len(spy) > 21 else 0.0

    rows = []
    for item in SECTOR_ETFS:
        d = MARKET_DATA_HUB.get_ohlcv(item["symbol"], n_days=90)
        c = d["close"]
        day_chg = (c[-1] / c[-2] - 1.0) * 100.0
        ret_5d = (c[-1] / c[-6] - 1.0) * 100.0 if len(c) > 6 else 0.0
        ret_20d = (c[-1] / c[-21] - 1.0) * 100.0 if len(c) > 21 else 0.0
        rel_strength = ret_20d - spy_ret_20
        rv_20 = float(np.std(np.diff(np.log(c[-21:])), ddof=1) * math.sqrt(252.0) * 100.0)

        if ret_20d > 2.0 and rel_strength > 0:
            regime = "LEADING"
        elif ret_20d > 0 and rel_strength <= 0:
            regime = "WEAKENING"
        elif ret_20d <= 0 and rel_strength > 0:
            regime = "IMPROVING"
        else:
            regime = "LAGGING"

        rows.append({
            "symbol": item["symbol"],
            "name": item["name"],
            "group": item["group"],
            "price": round(float(c[-1]), 2),
            "day_pct": round(float(day_chg), 2),
            "ret_5d_pct": round(float(ret_5d), 2),
            "ret_20d_pct": round(float(ret_20d), 2),
            "rel_strength_spy_pct": round(float(rel_strength), 2),
            "rv_20d_pct": round(rv_20, 1),
            "regime": regime,
            "source": d["source"],
        })

    rows.sort(key=lambda r: r["ret_20d_pct"], reverse=True)
    advancing = sum(1 for r in rows if r["day_pct"] > 0)
    return {
        "spy_20d_pct": round(float(spy_ret_20), 2),
        "breadth_advancing": advancing,
        "breadth_total": len(rows),
        "breadth_pct": round(advancing / max(1, len(rows)) * 100.0, 1),
        "sectors": rows,
    }


def compute_live_book_risk(prefer_live: bool = True) -> dict:
    """
    Computes live institutional risk analytics (Portfolio Beta to SPY, 99% Historical VaR,
    Expected Shortfall, and 6 Macro Crisis Stress Scenarios) directly on your live Alpaca
    Paper positions (or filled OMS blotter / representative model book if currently flat).
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    alpaca = OMS_ENGINE.get_alpaca_paper_account()
    equity = float(alpaca.get("equity") or 1_000_000.0)
    positions = alpaca.get("positions") or []
    book_source = "ALPACA_LIVE_POSITIONS"

    if not positions:
        # Aggregate filled OMS blotter positions if Alpaca account has no open positions yet
        blotter = OMS_ENGINE.get_blotter(limit=50)
        agg = {}
        for o in blotter.get("orders", []):
            if o["status"] in ("FILLED", "ALPACA_ACCEPTED"):
                sym = o["symbol"]
                signed_mv = o["notional"] if o["side"] == "BUY" else -o["notional"]
                agg[sym] = agg.get(sym, 0.0) + signed_mv
        if agg:
            book_source = "OMS_BLOTTER_POSITIONS"
            positions = [{"symbol": k, "market_value": v, "unrealized_pl": 0.0} for k, v in agg.items() if abs(v) > 1.0]
        else:
            # Representative institutional book preview when flat
            book_source = "MODEL_BENCHMARK_BOOK (NO OPEN POSITIONS)"
            positions = [
                {"symbol": "NVDA", "market_value": equity * 0.20, "unrealized_pl": 0.0},
                {"symbol": "AAPL", "market_value": equity * 0.20, "unrealized_pl": 0.0},
                {"symbol": "SPY", "market_value": equity * 0.25, "unrealized_pl": 0.0},
                {"symbol": "QQQ", "market_value": -equity * 0.15, "unrealized_pl": 0.0},
            ]

    spy_c = MARKET_DATA_HUB.get_ohlcv("SPY", n_days=120)["close"]
    spy_rets = np.diff(np.log(spy_c))
    n = len(spy_rets)

    port_pnl_stream = np.zeros(n)
    weighted_beta = 0.0
    gross_mv = 0.0
    net_mv = 0.0
    pos_breakdown = []

    for p in positions:
        sym = str(p["symbol"]).upper()
        mv = float(p.get("market_value", 0.0))
        gross_mv += abs(mv)
        net_mv += mv

        c = MARKET_DATA_HUB.get_ohlcv(sym, n_days=120)["close"]
        r = np.diff(np.log(c))
        k = min(n, len(r))
        r_aligned = r[-k:]
        spy_aligned = spy_rets[-k:]
        beta = float(np.cov(r_aligned, spy_aligned)[0, 1] / (np.var(spy_aligned) + 1e-12))
        weighted_beta += (mv / max(equity, 1.0)) * beta
        port_pnl_stream[-k:] += mv * r_aligned

        pos_breakdown.append({
            "symbol": sym,
            "market_value": round(mv, 2),
            "weight_pct": round(mv / max(equity, 1.0) * 100.0, 2),
            "beta_spy": round(beta, 2),
            "unrealized_pl": round(float(p.get("unrealized_pl", 0.0)), 2),
        })

    risk = PortfolioRiskEngine(confidence_level=0.99)
    var_99 = risk.calculate_var(port_pnl_stream)
    es_99 = risk.calculate_expected_shortfall(port_pnl_stream)

    # 6 Macro Crisis Stress Scenarios applied to actual book Beta * Equity
    beta_dollars = weighted_beta * equity
    scenarios = [
        {"name": "2020 COVID Liquidity Crash", "mkt_pct": -20.0},
        {"name": "2008 GFC Tail Shock", "mkt_pct": -30.0},
        {"name": "2018 Volmageddon Spike", "mkt_pct": -10.0},
        {"name": "FOMC Hawkish Surprise", "mkt_pct": -5.0},
        {"name": "Risk-On Melt-Up Rally", "mkt_pct": +10.0},
        {"name": "Soft-Landing Grind Up", "mkt_pct": +5.0},
    ]
    stress_results = [
        {
            "scenario": sc["name"],
            "market_shock_pct": sc["mkt_pct"],
            "est_book_pnl": round(beta_dollars * (sc["mkt_pct"] / 100.0), 2),
            "est_equity_impact_pct": round(weighted_beta * sc["mkt_pct"], 2),
        }
        for sc in scenarios
    ]

    return {
        "book_source": book_source,
        "account_equity": round(equity, 2),
        "gross_exposure": round(gross_mv, 2),
        "net_exposure": round(net_mv, 2),
        "portfolio_beta_spy": round(weighted_beta, 3),
        "var_99_daily": round(var_99, 2),
        "es_99_daily": round(es_99, 2),
        "var_pct_equity": round(var_99 / max(equity, 1.0) * 100.0, 2),
        "positions": pos_breakdown,
        "stress_scenarios": stress_results,
    }
