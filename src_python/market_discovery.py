"""
Dynamic Market-Wide Breakout, Unusual-RVOL, Pre-Market Gap, and Analyst Upgrade/Downgrade Discovery Engine.

Scans beyond fixed watchlists by fusing:
  1. Live Market-Wide Movers & Most-Actives (Alpaca Screener, Polygon Snapshot Gainers/Losers, Yahoo Screeners)
  2. 32-Ticker Emerging Mid/Small-Cap Optionable Disruptor Pool (Nuclear SMR, High-Speed AI Interconnects,
     Space/eVTOL/Defense, Next-Gen Fintech/Consumer, Cloud/Cyber, Gene-Editing Biotech)
  3. Unusual Relative Volume (RVOL), Pre-Market / Overnight Gap %, and 20D / 52W Breakout Detection
  4. Live Finnhub Analyst Recommendation Velocity (3-Month Buy-% Delta) & Price-Target Upside %
  5. Exact C++17 OTM CALL / PUT Swing Contract Structuring + Automatic Signal Vault Persistence.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import math
import time
import numpy as np

from src_python.alpha_engine import _build_fast_otm_option_suggestion
from src_python.institutional_feeds import INSTITUTIONAL_FEEDS
from src_python.live_market_data import (
    EMERGING_DISCOVERY_POOL,
    INSTITUTIONAL_UNIVERSE,
    MARKET_DATA_HUB,
    UNIVERSE_BY_SYMBOL,
)

_DISCOVERY_CACHE: dict[str, tuple[float, dict]] = {}
_CORE_EXCLUSION = {item["symbol"] for item in INSTITUTIONAL_UNIVERSE}
_COMMON_ETF_EXCLUSION = {
    "SPY", "QQQ", "IWM", "DIA", "TLT", "GLD", "SLV", "USO", "XLF", "XLK", "XLE",
    "XLV", "SMH", "SOXX", "ARKK", "VOO", "VTI", "TQQQ", "SQQQ", "SOXL", "SOXS",
    "NVDL", "NVDD", "TSLL", "MSTU", "MSTX", "CONL", "UVXY", "SVIX", "HYG", "EEM",
    "FXI", "KWEB", "XBI", "LABU", "LABD", "BITO", "IBIT", "ETHA",
}


def discover_dynamic_market_breakouts_and_upgrades(
    limit: int = 12,
    capital: float = 100_000.0,
    risk_pct: float = 1.0,
    prefer_live: bool = True,
    log_to_vault: bool = True,
) -> dict:
    """
    Discovers newly breaking optionable US growth/mid-cap stocks outside the mega-cap core,
    ranking them by Unusual RVOL, Pre-Market/Overnight Gap %, 20D/52W Breakout strength,
    and Live Analyst Upgrade Velocity, with an exact OTM CALL/PUT option ticket for each.
    """
    cache_key = f"dyn_disc:{limit}:{round(capital)}:{round(risk_pct,2)}:{prefer_live}"
    hit = _DISCOVERY_CACHE.get(cache_key)
    if hit is not None and (time.time() - hit[0]) < 90:
        return hit[1]

    MARKET_DATA_HUB.prefer_live = prefer_live
    candidate_specs: dict[str, dict] = {}

    # 1. Live market-wide movers & unusual-volume leaders
    live_mover_count = 0
    if prefer_live:
        try:
            movers = INSTITUTIONAL_FEEDS.get_live_market_movers(top=18)
        except Exception:
            movers = []
        for m in movers:
            sym = m["symbol"]
            if sym in _CORE_EXCLUSION or sym in _COMMON_ETF_EXCLUSION:
                continue
            known = UNIVERSE_BY_SYMBOL.get(sym, {})
            candidate_specs[sym] = {
                "symbol": sym,
                "name": known.get("name") or m.get("name") or sym,
                "sector": known.get("sector") or "Dynamic Market Mover",
                "tier": "HIGH_POTENTIAL",
                "theme": known.get("theme") or "dynamic_breakout",
                "discovery_origin": m.get("discovery_source", "LIVE_MARKET_MOVER"),
            }
            live_mover_count += 1
            if len(candidate_specs) >= 14:
                break

    # 2. Merge Emerging Optionable Disruptor Pool so we always inspect 32+ high-beta growth candidates
    for spec in EMERGING_DISCOVERY_POOL:
        sym = spec["symbol"]
        if sym not in candidate_specs:
            candidate_specs[sym] = {
                **spec,
                "discovery_origin": "EMERGING_GROWTH_SCANNER",
            }
        if len(candidate_specs) >= 32:
            break

    specs_list = list(candidate_specs.values())
    risk_budget_usd = max(100.0, float(capital) * (float(risk_pct) / 100.0))

    def _evaluate_candidate(spec: dict) -> dict | None:
        sym = spec["symbol"]
        try:
            ohlcv = MARKET_DATA_HUB.get_ohlcv(sym, n_days=140)
            closes = ohlcv["close"]
            opens = ohlcv["open"]
            highs = ohlcv["high"]
            lows = ohlcv["low"]
            vols = ohlcv["volume"]
            if len(closes) < 25:
                return None
        except Exception:
            return None

        spot = float(closes[-1])
        if spot < 5.0:
            return None
        prev_close = max(0.01, float(closes[-2]))
        today_open = float(opens[-1]) if len(opens) == len(closes) else spot

        # Pre-market / extended-hours live quote check against last daily close
        premarket_gap_pct = (today_open - prev_close) / prev_close * 100.0
        if prefer_live:
            try:
                q = INSTITUTIONAL_FEEDS.get_alpaca_latest_quote(sym)
                if q and q.get("bid", 0) > 0 and q.get("ask", 0) > 0:
                    live_mid = 0.5 * (float(q["bid"]) + float(q["ask"]))
                    ext_gap = (live_mid - spot) / spot * 100.0
                    if abs(ext_gap) > abs(premarket_gap_pct) and abs(ext_gap) < 35.0:
                        premarket_gap_pct = ext_gap
                        spot = live_mid
            except Exception:
                pass

        day_change_pct = (spot - prev_close) / prev_close * 100.0
        ret_5d_pct = (spot / max(0.01, float(closes[-6])) - 1.0) * 100.0
        ret_20d_pct = (spot / max(0.01, float(closes[-21])) - 1.0) * 100.0

        avg_vol_20 = float(np.mean(vols[-21:-1]) + 1e-6)
        rvol = float(np.clip(vols[-1] / avg_vol_20, 0.25, 12.0))

        high_20d = float(np.max(highs[-21:-1]))
        low_20d = float(np.min(lows[-21:-1]))
        high_52w = float(np.max(highs))
        pct_from_52w_high = (spot - high_52w) / max(0.01, high_52w) * 100.0

        is_52w_breakout = spot >= high_52w * 0.985
        is_20d_breakout = spot >= high_20d * 0.998
        is_20d_breakdown = spot <= low_20d * 1.002

        log_rets = np.diff(np.log(np.maximum(0.01, closes[-45:])))
        rv_20 = float(np.std(log_rets[-20:], ddof=1) * math.sqrt(252.0)) if len(log_rets) >= 20 else 0.50
        iv_est = float(np.clip(rv_20 * 1.12 + 0.02, 0.20, 1.35))

        prev_c = np.concatenate([[closes[0]], closes[:-1]])
        tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)))
        atr14 = max(0.05, float(np.mean(tr[-14:])))

        # Directional Momentum + RVOL + Gap pre-score
        bull_thrust = (
            0.35 * (day_change_pct / max(1.0, atr14 / spot * 100.0))
            + 0.30 * (ret_5d_pct / max(2.0, rv_20 * 100.0 * math.sqrt(5 / 252)))
            + 0.25 * (ret_20d_pct / max(4.0, rv_20 * 100.0 * math.sqrt(20 / 252)))
            + (0.45 if is_20d_breakout else (-0.45 if is_20d_breakdown else 0.0))
            + (0.35 if is_52w_breakout else 0.0)
        )
        rvol_boost = min(1.1, max(0.0, (rvol - 1.0) * 0.55))
        signed_z = float(np.clip(bull_thrust * (1.0 + 0.25 * rvol_boost), -2.8, 2.8))
        side = "LONG" if signed_z >= 0.0 else "SHORT"

        if is_52w_breakout and side == "LONG":
            catalyst_tag = "52W_HIGH_RVOL_BREAKOUT"
        elif is_20d_breakout and side == "LONG":
            catalyst_tag = "20D_RANGE_BREAKOUT"
        elif abs(premarket_gap_pct) >= 2.2:
            catalyst_tag = "PREMARKET_GAP_SURGE" if premarket_gap_pct > 0 else "PREMARKET_GAP_BREAKDOWN"
        elif rvol >= 1.45:
            catalyst_tag = "UNUSUAL_RVOL_ACCUMULATION" if side == "LONG" else "UNUSUAL_RVOL_DISTRIBUTION"
        elif is_20d_breakdown and side == "SHORT":
            catalyst_tag = "20D_SUPPORT_BREAKDOWN"
        else:
            catalyst_tag = "EMERGING_MOMENTUM_CONTINUATION"

        return {
            "spec": spec,
            "symbol": sym,
            "spot": round(spot, 2),
            "atr14": round(atr14, 2),
            "iv_est": iv_est,
            "rv_20": rv_20,
            "premarket_gap_pct": round(premarket_gap_pct, 2),
            "day_change_pct": round(day_change_pct, 2),
            "ret_5d_pct": round(ret_5d_pct, 2),
            "ret_20d_pct": round(ret_20d_pct, 2),
            "rvol": round(rvol, 2),
            "pct_from_52w_high": round(pct_from_52w_high, 2),
            "signed_z": round(signed_z, 3),
            "side": side,
            "catalyst_tag": catalyst_tag,
            "data_source": ohlcv.get("source", "LIVE"),
        }

    if prefer_live and len(specs_list) > 6:
        with ThreadPoolExecutor(max_workers=6) as pool:
            raw_evals = list(pool.map(_evaluate_candidate, specs_list))
    else:
        raw_evals = [_evaluate_candidate(s) for s in specs_list]

    valid = [x for x in raw_evals if x is not None]
    valid.sort(
        key=lambda x: abs(x["signed_z"]) + min(0.9, max(0.0, x["rvol"] - 1.0) * 0.45) + min(0.6, abs(x["premarket_gap_pct"]) * 0.12),
        reverse=True,
    )
    finalists = valid[: max(limit, 10)]

    # Enrich top finalists with live Finnhub Analyst Rating Changes & Price-Target Upside
    def _enrich_analyst_and_option(item: dict) -> dict:
        sym = item["symbol"]
        spot = item["spot"]
        spec = item["spec"]
        side = item["side"]
        z = item["signed_z"]
        atr14 = item["atr14"]

        buy_pct = 62.0
        rev_vel_pts = 0.0
        target_mean = round(spot * (1.14 if side == "LONG" else 0.94), 2)
        n_analysts = 8
        analyst_source = "QUANT_CONSENSUS_PROXY"

        if prefer_live:
            try:
                fh = INSTITUTIONAL_FEEDS.get_finnhub_metrics_and_peers(sym)
                an = (fh or {}).get("analyst") or {}
                if int(an.get("n_analysts") or 0) > 0:
                    buy_pct = float(an.get("buy_pct_now", 62.0))
                    rev_vel_pts = float(an.get("revision_velocity_pts", 0.0))
                    n_analysts = int(an.get("n_analysts", 8))
                    analyst_source = "LIVE_FINNHUB_ANALYST_RATINGS"
                if an.get("target_mean"):
                    target_mean = round(float(an["target_mean"]), 2)
                    analyst_source = "LIVE_FINNHUB_ANALYST_RATINGS"
            except Exception:
                pass

        target_upside_pct = round((target_mean - spot) / max(0.01, spot) * 100.0, 1)
        if rev_vel_pts >= 3.5 or (buy_pct >= 75.0 and target_upside_pct >= 12.0):
            analyst_verdict = "ANALYST_UPGRADE_ACCELERATION"
            analyst_bonus = 6.5 if side == "LONG" else -3.5
        elif rev_vel_pts <= -3.5 or (buy_pct <= 38.0 and target_upside_pct <= -5.0):
            analyst_verdict = "ANALYST_DOWNGRADE_PRESSURE"
            analyst_bonus = 6.5 if side == "SHORT" else -4.0
        elif buy_pct >= 68.0:
            analyst_verdict = "STRONG_BUY_CONSENSUS"
            analyst_bonus = 3.5 if side == "LONG" else -1.5
        else:
            analyst_verdict = "NEUTRAL_ANALYST_COVERAGE"
            analyst_bonus = 0.0

        discovery_score = round(float(np.clip(
            52.0
            + abs(z) * 13.5
            + min(10.0, max(0.0, item["rvol"] - 1.0) * 6.5)
            + min(6.0, abs(item["premarket_gap_pct"]) * 1.4)
            + analyst_bonus,
            42.0,
            97.5,
        )), 1)

        if side == "LONG":
            stop_loss = round(spot - 1.5 * atr14, 2)
            pt1 = round(spot + 2.1 * atr14, 2)
            pt2 = round(spot + 3.4 * atr14, 2)
            action = "STRONG BUY" if discovery_score >= 76.0 else "BUY"
        else:
            stop_loss = round(spot + 1.5 * atr14, 2)
            pt1 = round(max(0.5, spot - 2.1 * atr14), 2)
            pt2 = round(max(0.5, spot - 3.4 * atr14), 2)
            action = "STRONG SELL" if discovery_score >= 76.0 else "SELL"

        opt = _build_fast_otm_option_suggestion(
            symbol=sym,
            spot=spot,
            side=side,
            composite=z,
            implied_vol=item["iv_est"],
            pt1=pt1,
            stop_loss=stop_loss,
            dollar_risk_budget=risk_budget_usd,
        )

        return {
            "symbol": sym,
            "name": spec["name"],
            "sector": spec["sector"],
            "tier": "HIGH_POTENTIAL",
            "theme": spec.get("theme", "dynamic_breakout"),
            "discovery_origin": spec.get("discovery_origin", "EMERGING_GROWTH_SCANNER"),
            "data_source": item["data_source"],
            "spot": spot,
            "premarket_gap_pct": item["premarket_gap_pct"],
            "day_change_pct": item["day_change_pct"],
            "ret_5d_pct": item["ret_5d_pct"],
            "ret_20d_pct": item["ret_20d_pct"],
            "rvol": item["rvol"],
            "pct_from_52w_high": item["pct_from_52w_high"],
            "catalyst_tag": item["catalyst_tag"],
            "side": side,
            "action": action,
            "alpha_zscore": z,
            "conviction": discovery_score,
            "discovery_score": discovery_score,
            "win_prob_pct": round(float(np.clip(50.0 + (discovery_score - 50.0) * 0.43, 49.0, 73.0)), 1),
            "regime": "TRENDING" if abs(z) >= 0.9 else "BREAKOUT_IGNITION",
            "entry_price": spot,
            "stop_loss": stop_loss,
            "pt1": pt1,
            "pt2": pt2,
            "atr14": atr14,
            "implied_vol_pct": round(item["iv_est"] * 100.0, 1),
            "realized_vol_pct": round(item["rv_20"] * 100.0, 1),
            "earnings_blackout": False,
            "days_to_earnings": 30,
            "analyst_ratings": {
                "source": analyst_source,
                "verdict": analyst_verdict,
                "buy_consensus_pct": round(buy_pct, 1),
                "revision_velocity_3m_pts": round(rev_vel_pts, 2),
                "n_analysts": n_analysts,
                "target_mean_price": target_mean,
                "target_upside_pct": target_upside_pct,
            },
            "suggested_option": opt,
            "factors": {
                "momentum": round(z, 2),
                "rvol_surge": round(item["rvol"], 2),
                "premarket_gap": item["premarket_gap_pct"],
                "analyst_delta": round(rev_vel_pts, 2),
            },
        }

    if prefer_live and len(finalists) > 3:
        with ThreadPoolExecutor(max_workers=5) as pool:
            enriched = list(pool.map(_enrich_analyst_and_option, finalists))
    else:
        enriched = [_enrich_analyst_and_option(f) for f in finalists]

    enriched.sort(key=lambda x: x["discovery_score"], reverse=True)
    selected = enriched[: max(1, int(limit))]

    if log_to_vault and prefer_live:
        try:
            from src_python.signal_vault import SIGNAL_VAULT
            batch = []
            for d in selected[:5]:
                if d["discovery_score"] < 66.0:
                    continue
                op = d["suggested_option"]
                an = d["analyst_ratings"]
                batch.append({
                    "symbol": d["symbol"],
                    "company_name": d["name"],
                    "sector": d["sector"],
                    "tier": "HIGH_POTENTIAL",
                    "theme": d.get("theme", "dynamic_breakout"),
                    "source_desk": "DYNAMIC_DISCOVERY",
                    "direction": "BULLISH" if d["side"] == "LONG" else "BEARISH",
                    "action_label": f"BREAKOUT · BUY {op['option_type']}",
                    "conviction_score": d["discovery_score"],
                    "win_prob_pct": d["win_prob_pct"],
                    "spot_at_signal": d["spot"],
                    "equity_entry": d["entry_price"],
                    "equity_stop": d["stop_loss"],
                    "equity_pt1": d["pt1"],
                    "equity_pt2": d["pt2"],
                    "option_type": op["option_type"],
                    "otm_strike": op["strike"],
                    "expiry_date": op["expiry_date"],
                    "dte_days": op["dte_days"],
                    "occ_symbol": op["occ_symbol"],
                    "option_entry_premium": op["entry_premium"],
                    "option_delta": op["delta"],
                    "option_iv_pct": op["iv_pct"],
                    "option_breakeven": op["breakeven"],
                    "option_stop_price": op["option_stop_price"],
                    "option_pt1_price": op["option_pt1_price"],
                    "option_ev_roi_pct": op["target_roi_pct"],
                    "recommended_contracts": max(1, int(op.get("recommended_contracts", 1))),
                    "defined_risk_spread": f"{d['catalyst_tag']} · RVOL {d['rvol']}x · {an['verdict']}",
                    "rationale": (
                        f"{d['catalyst_tag']} ({d['discovery_origin']}): Gap {d['premarket_gap_pct']:+.2f}%, "
                        f"RVOL {d['rvol']}x, Analyst Buy {an['buy_consensus_pct']}% (3M Δ {an['revision_velocity_3m_pts']:+.1f} pts, Target ${an['target_mean_price']})."
                    ),
                })
            if batch:
                SIGNAL_VAULT.record_batch(batch)
        except Exception:
            pass

    res = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "candidates_inspected": len(specs_list),
        "live_market_movers_ingested": live_mover_count,
        "discoveries_returned": len(selected),
        "discoveries": selected,
    }
    _DISCOVERY_CACHE[cache_key] = (time.time(), res)
    return res
