from concurrent.futures import ThreadPoolExecutor
import math
from datetime import datetime, timedelta, timezone
import numpy as np

try:
    import quant_math
except ImportError:
    quant_math = None

from src_python.live_market_data import (
    INSTITUTIONAL_UNIVERSE,
    MARKET_DATA_HUB,
    get_alpha_universe_specs,
)
from src_python.nlp_extractor import FinBERTAlphaExtractor
from src_python.self_improving_engine import SELF_IMPROVER


def _snap_option_strike(raw_strike: float, spot: float) -> float:
    if spot < 25.0:
        inc = 0.5
    elif spot < 100.0:
        inc = 1.0
    elif spot < 250.0:
        inc = 2.5
    else:
        inc = 5.0
    return round(round(raw_strike / inc) * inc, 2)


def _next_friday_expiry(target_dte: int = 21) -> tuple[str, int]:
    today = datetime.now(timezone.utc).date()
    exp = today + timedelta(days=max(7, int(target_dte)))
    while exp.weekday() != 4:  # Friday
        exp += timedelta(days=1)
    dte = max(1, (exp - today).days)
    return exp.isoformat(), dte


def _build_occ(symbol: str, expiry_iso: str, option_type: str, strike: float) -> str:
    root = symbol.strip().upper()[:6]
    exp_dt = datetime.strptime(expiry_iso[:10], "%Y-%m-%d").date()
    cp = "C" if option_type.upper().startswith("C") else "P"
    return f"{root}{exp_dt.strftime('%y%m%d')}{cp}{int(round(strike * 1000.0)):08d}"


def _build_fast_otm_option_suggestion(
    symbol: str,
    spot: float,
    side: str,
    composite: float,
    implied_vol: float,
    pt1: float,
    stop_loss: float,
    dollar_risk_budget: float,
) -> dict:
    """Computes an institutional OTM Call/Put swing contract (~21 DTE, ~0.35 |delta|) using C++17 Black-Scholes."""
    is_call = (side == "LONG") or (side == "NEUTRAL" and composite >= 0.0)
    opt_type = "CALL" if is_call else "PUT"
    target_dte = 18 if abs(composite) >= 1.1 else 25
    exp_iso, dte_days = _next_friday_expiry(target_dte)
    T = max(1.0 / 365.0, dte_days / 365.0)
    iv = float(np.clip(implied_vol, 0.14, 1.35))
    rate = 0.043

    # Target ~0.40 sigma OTM over remaining horizon (~0.33 - 0.40 |delta|)
    otm_dist_pct = float(np.clip(0.42 * iv * math.sqrt(T), 0.015, 0.085))
    raw_k = spot * (1.0 + otm_dist_pct) if is_call else spot * (1.0 - otm_dist_pct)
    strike = _snap_option_strike(raw_k, spot)
    if is_call and strike <= spot:
        strike = _snap_option_strike(spot * 1.018, spot)
    elif (not is_call) and strike >= spot:
        strike = _snap_option_strike(spot * 0.982, spot)

    if quant_math is not None:
        cpp = quant_math.AnalyticalPricingEngine()
        g = cpp.black_scholes_greeks(spot, strike, T, rate, iv, is_call)
        prem = max(0.08, float(g.price))
        delta = float(g.delta)
        theta = float(g.theta)
        T_target = max(3.0 / 365.0, (dte_days * 0.65) / 365.0)
        pt1_spot = pt1 if side != "NEUTRAL" else (spot * (1.04 if is_call else 0.96))
        sl_spot = stop_loss if side != "NEUTRAL" else (spot * (0.97 if is_call else 1.03))
        pt1_opt = float(
            cpp.black_scholes_call(pt1_spot, strike, T_target, rate, iv)
            if is_call
            else cpp.black_scholes_put(pt1_spot, strike, T_target, rate, iv)
        )
        sl_opt = float(
            cpp.black_scholes_call(sl_spot, strike, max(3.0 / 365.0, (dte_days * 0.80) / 365.0), rate, iv)
            if is_call
            else cpp.black_scholes_put(sl_spot, strike, max(3.0 / 365.0, (dte_days * 0.80) / 365.0), rate, iv)
        )
    else:
        prem = max(0.15, spot * iv * math.sqrt(T) * 0.26)
        delta = 0.36 if is_call else -0.36
        theta = -prem / max(10.0, dte_days * 1.6)
        pt1_opt = prem * 1.75
        sl_opt = prem * 0.52

    prem_r = round(prem, 2)
    pt1_opt_r = round(max(prem_r * 1.25, pt1_opt), 2)
    sl_opt_r = round(min(prem_r * 0.65, max(0.03, sl_opt)), 2)
    be = round(strike + prem_r, 2) if is_call else round(max(0.01, strike - prem_r), 2)
    risk_per_contract = max(10.0, (prem_r - sl_opt_r) * 100.0)
    contracts = max(1, min(40, int(max(100.0, dollar_risk_budget) / risk_per_contract))) if side != "NEUTRAL" else 0
    exp_roi_pct = round((pt1_opt_r - prem_r) / max(0.05, prem_r) * 100.0, 1)

    return {
        "option_type": opt_type,
        "strike": strike,
        "expiry_date": exp_iso,
        "dte_days": dte_days,
        "occ_symbol": _build_occ(symbol, exp_iso, opt_type, strike),
        "entry_premium": prem_r,
        "delta": round(delta, 3),
        "theta_daily": round(theta / 365.0, 3) if abs(theta) > 2.0 else round(theta, 3),
        "iv_pct": round(iv * 100.0, 1),
        "breakeven": be,
        "option_stop_price": sl_opt_r,
        "option_pt1_price": pt1_opt_r,
        "target_roi_pct": exp_roi_pct,
        "recommended_contracts": contracts,
    }


def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _rsi(closes: np.ndarray, period: int = 14) -> float:
    deltas = np.diff(closes[-(period + 20):])
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.mean(gains[-period:])
    avg_loss = np.mean(losses[-period:]) + 1e-12
    rs = avg_gain / avg_loss
    return float(100.0 - 100.0 / (1.0 + rs))


def _atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    prev_close = np.concatenate([[closes[0]], closes[:-1]])
    tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_close), np.abs(lows - prev_close)))
    return float(np.mean(tr[-period:]))


class InstitutionalAlphaEngine:
    """
    Multi-Factor Systematic Alpha Generation & Trade Structuring Engine (LIVE FREE-API ENABLED).
    Combines:
      1. Risk-Adjusted Time-Series Momentum (TSMOM 20d/60d EMA)
      2. Mean-Reversion Z-Score & RSI Regime Timing
      3. Volatility Risk Premium (IV - RV spread) & Skew Factor
      4. Volume-Price Order-Flow Imbalance Proxy
      5. Live Yahoo Finance RSS News Sentiment & Earnings Blackout Filter
      6. ATR-Calibrated Entry, Stop-Loss (SL), Profit Targets (PT1/PT2), R:R, Half-Kelly Sizing,
         and C++17 OTM Call/Put Option Contract Structuring across High-Potential & Core Universes.
    """

    def __init__(self, prefer_live: bool = True):
        self.prefer_live = prefer_live
        self.nlp = FinBERTAlphaExtractor(prefer_live=prefer_live)

    def analyze_symbol(
        self,
        spec: dict,
        portfolio_capital: float = 1_000_000.0,
        risk_per_trade_pct: float = 1.0,
        seed_offset: int = 0,
        include_news: bool = True,
    ) -> dict:
        MARKET_DATA_HUB.prefer_live = self.prefer_live
        data = MARKET_DATA_HUB.get_ohlcv(spec["symbol"], n_days=140, seed_offset=seed_offset)

        closes = data["close"]
        highs = data["high"]
        lows = data["low"]
        volumes = data["volume"]

        spot = float(closes[-1])
        prev_close = float(closes[-2])
        day_change_pct = (spot - prev_close) / prev_close * 100.0

        log_rets = np.diff(np.log(closes))
        rv_20 = float(np.std(log_rets[-20:], ddof=1) * math.sqrt(252.0))
        rv_60 = float(np.std(log_rets[-60:], ddof=1) * math.sqrt(252.0))

        # Live News Sentiment & Earnings Blackout Filter
        news_info = self.nlp.analyze_symbol_live(spec["symbol"]) if include_news else {
            "sentiment_score": 0.0, "volatility_shock_multiplier": 1.0,
            "days_to_earnings": 30, "earnings_blackout": False, "headlines": [], "source": "OFF"
        }
        sentiment_score = float(news_info["sentiment_score"])
        vol_shock_mult = float(news_info["volatility_shock_multiplier"])

        implied_vol = max(0.10, (rv_20 * 1.12 + 0.015) * vol_shock_mult)
        vrp = implied_vol - rv_20

        ema9 = _ema(closes, 9)
        ema21 = _ema(closes, 21)
        ema50 = _ema(closes, 50)
        atr14 = _atr(highs, lows, closes, 14)
        atr_pct = atr14 / spot * 100.0
        rsi14 = _rsi(closes, 14)

        # Factor 1: Risk-Adjusted Momentum
        ret_20 = (closes[-1] / closes[-21] - 1.0)
        ret_60 = (closes[-1] / closes[-61] - 1.0)
        trend_align = 1.0 if (ema9[-1] > ema21[-1] > ema50[-1]) else (-1.0 if (ema9[-1] < ema21[-1] < ema50[-1]) else 0.0)
        mom_score = float(np.clip((0.55 * ret_20 + 0.45 * ret_60) / (rv_60 * math.sqrt(40 / 252) + 1e-6) + 0.45 * trend_align, -2.5, 2.5))

        # Factor 2: Mean-Reversion / Pullback Timing
        ma20 = float(np.mean(closes[-20:]))
        std20 = float(np.std(closes[-20:], ddof=1) + 1e-6)
        bb_z = (spot - ma20) / std20
        mr_score = float(np.clip(-0.65 * bb_z + (50.0 - rsi14) / 25.0, -2.5, 2.5))

        # Factor 3: Volatility Regime & VRP Edge
        vol_ratio = rv_20 / (rv_60 + 1e-6)
        vol_score = float(np.clip((1.05 - vol_ratio) * 2.0 + (vrp - 0.02) * 8.0, -2.0, 2.0))

        # Factor 4: Volume / Order-Flow Confirmation
        vol_ma20 = float(np.mean(volumes[-20:]) + 1e-6)
        vol_z = (volumes[-1] / vol_ma20) - 1.0
        flow_score = float(np.clip(np.sign(closes[-1] - closes[-5]) * min(2.0, max(0.0, vol_z + 0.5)), -2.0, 2.0))

        # Regime classification + Live News Sentiment blend
        # Regime weights come from the Self-Learning champion generation (factory prior =
        # HIGH_VOL 0.27/0.33/0.18/0.12, TRENDING 0.44/0.16/0.14/0.16, MEAN_REVERTING 0.23/0.41/0.14/0.12, sentiment 0.10).
        if vol_ratio > 1.25:
            regime = "HIGH_VOL_STRESS"
        elif abs(mom_score) > 0.85:
            regime = "TRENDING"
        else:
            regime = "MEAN_REVERTING"
        lw = SELF_IMPROVER.get_alpha_weights(regime)
        composite = (
            lw["momentum"] * mom_score + lw["mean_reversion"] * mr_score + lw["volatility"] * vol_score
            + lw["flow"] * flow_score + lw["sentiment"] * (sentiment_score * 2.0)
        )
        research_overlay = SELF_IMPROVER.compute_research_overlay(closes, highs, lows, volumes)
        if research_overlay != 0.0:
            composite += research_overlay

        composite = float(np.clip(composite, -2.5, 2.5))
        conviction = float(np.clip(round(50.0 + abs(composite) * 18.5, 1) if abs(composite) >= 0.28 else round(38.0 + abs(composite) * 25.0, 1), 5.0, 96.0))

        if composite >= 0.85:
            action, side = "STRONG BUY", "LONG"
        elif composite >= 0.28:
            action, side = "BUY", "LONG"
        elif composite <= -0.85:
            action, side = "STRONG SELL", "SHORT"
        elif composite <= -0.28:
            action, side = "SELL", "SHORT"
        else:
            action, side = "HOLD", "NEUTRAL"

        support_20 = float(np.min(lows[-20:]))
        resist_20 = float(np.max(highs[-20:]))
        # Widen stops slightly if inside earnings blackout window
        event_sl_mult = 1.25 if news_info["earnings_blackout"] else 1.0
        # Adaptive Conformal Inference band multiplier (1.0 until the self-learning loop has calibrated it)
        aci_band = SELF_IMPROVER.get_conformal_band_multiplier()

        if side == "LONG":
            if spot > ema9[-1] + 0.5 * atr14:
                entry_price = round(float(ema9[-1] + 0.15 * atr14), 2)
                entry_timing = f"Limit Buy on pullback to ${entry_price:.2f} (EMA9 zone)"
            else:
                entry_price = round(spot, 2)
                entry_timing = f"Immediate Market / Limit at ${entry_price:.2f} (Breakout/Support)"

            sl_dist = max(1.4 * atr14 * event_sl_mult * aci_band, 0.015 * entry_price)
            stop_loss = round(max(support_20 - 0.25 * atr14, entry_price - sl_dist), 2)
            if stop_loss >= entry_price - 0.5 * atr14:
                stop_loss = round(entry_price - 1.5 * atr14 * event_sl_mult, 2)

            risk_per_share = max(0.01, entry_price - stop_loss)
            pt1 = round(entry_price + 1.8 * risk_per_share, 2)
            pt2 = round(entry_price + 3.0 * risk_per_share, 2)
            sl_pct = round((stop_loss - entry_price) / entry_price * 100.0, 2)
            pt1_pct = round((pt1 - entry_price) / entry_price * 100.0, 2)
            pt2_pct = round((pt2 - entry_price) / entry_price * 100.0, 2)
            rr_ratio = round((pt2 - entry_price) / risk_per_share, 2)

        elif side == "SHORT":
            if spot < ema9[-1] - 0.5 * atr14:
                entry_price = round(float(ema9[-1] - 0.15 * atr14), 2)
                entry_timing = f"Limit Short on bounce to ${entry_price:.2f} (EMA9 resistance)"
            else:
                entry_price = round(spot, 2)
                entry_timing = f"Immediate Short / Limit at ${entry_price:.2f} (Momentum breakdown)"

            sl_dist = max(1.4 * atr14 * event_sl_mult * aci_band, 0.015 * entry_price)
            stop_loss = round(min(resist_20 + 0.25 * atr14, entry_price + sl_dist), 2)
            if stop_loss <= entry_price + 0.5 * atr14:
                stop_loss = round(entry_price + 1.5 * atr14 * event_sl_mult, 2)

            risk_per_share = max(0.01, stop_loss - entry_price)
            pt1 = round(max(0.01, entry_price - 1.8 * risk_per_share), 2)
            pt2 = round(max(0.01, entry_price - 3.0 * risk_per_share), 2)
            sl_pct = round((stop_loss - entry_price) / entry_price * 100.0, 2)
            pt1_pct = round((entry_price - pt1) / entry_price * 100.0, 2)
            pt2_pct = round((entry_price - pt2) / entry_price * 100.0, 2)
            rr_ratio = round((entry_price - pt2) / risk_per_share, 2)

        else:
            entry_price = round(spot, 2)
            entry_timing = f"Wait for breakout > ${resist_20:.2f} or support test < ${support_20:.2f}"
            stop_loss = round(spot - 1.5 * atr14, 2)
            pt1 = round(spot + 2.0 * atr14, 2)
            pt2 = round(spot + 3.2 * atr14, 2)
            risk_per_share = max(0.01, spot - stop_loss)
            sl_pct = round((stop_loss - spot) / spot * 100.0, 2)
            pt1_pct = round((pt1 - spot) / spot * 100.0, 2)
            pt2_pct = round((pt2 - spot) / spot * 100.0, 2)
            rr_ratio = round((pt2 - spot) / risk_per_share, 2)

        # Half-Kelly & Risk-Budget sizing (halved automatically during earnings blackout)
        est_win_prob = float(np.clip(0.46 + abs(composite) * 0.075, 0.45, 0.66))
        kelly_full = max(0.0, est_win_prob - (1.0 - est_win_prob) / max(rr_ratio, 0.5))
        blackout_scale = 0.5 if news_info["earnings_blackout"] else 1.0
        half_kelly_pct = round(min(15.0, kelly_full * 50.0) * blackout_scale, 2) if side != "NEUTRAL" else 0.0

        dollar_risk_budget = portfolio_capital * (risk_per_trade_pct / 100.0) * blackout_scale
        shares_by_risk = int(dollar_risk_budget / risk_per_share) if side != "NEUTRAL" else 0
        max_shares_by_cap = int((portfolio_capital * 0.15 * blackout_scale) / entry_price)
        suggested_shares = min(shares_by_risk, max_shares_by_cap)
        position_notional = round(suggested_shares * entry_price, 2)

        suggested_option = _build_fast_otm_option_suggestion(
            symbol=spec["symbol"],
            spot=spot,
            side=side,
            composite=composite,
            implied_vol=implied_vol,
            pt1=pt1,
            stop_loss=stop_loss,
            dollar_risk_budget=dollar_risk_budget,
        )

        return {
            "symbol": spec["symbol"],
            "name": spec["name"],
            "sector": spec["sector"],
            "tier": spec.get("tier", "MEGA_CORE"),
            "theme": spec.get("theme", "core"),
            "data_source": data["source"],
            "last_bar_date": data["dates"][-1],
            "spot": round(spot, 2),
            "day_change_pct": round(day_change_pct, 2),
            "action": action,
            "side": side,
            "conviction": conviction,
            "win_prob_pct": round(est_win_prob * 100.0, 1),
            "alpha_zscore": round(composite, 3),
            "regime": regime,
            "entry_price": entry_price,
            "entry_timing": entry_timing,
            "stop_loss": stop_loss,
            "sl_pct": sl_pct,
            "pt1": pt1,
            "pt1_pct": pt1_pct,
            "pt2": pt2,
            "pt2_pct": pt2_pct,
            "risk_reward": rr_ratio,
            "atr14": round(atr14, 2),
            "atr_pct": round(atr_pct, 2),
            "rsi14": round(rsi14, 1),
            "realized_vol_pct": round(rv_20 * 100.0, 1),
            "implied_vol_pct": round(implied_vol * 100.0, 1),
            "vrp_pct": round(vrp * 100.0, 2),
            "sentiment_score": sentiment_score,
            "days_to_earnings": news_info["days_to_earnings"],
            "earnings_blackout": news_info["earnings_blackout"],
            "news_source": news_info["source"],
            "headlines": news_info["headlines"][:3],
            "half_kelly_pct": half_kelly_pct,
            "suggested_shares": suggested_shares,
            "position_notional": position_notional,
            "suggested_option": suggested_option,
            "factors": {
                "momentum": round(mom_score, 2),
                "mean_reversion": round(mr_score, 2),
                "vol_vrp": round(vol_score, 2),
                "order_flow": round(flow_score, 2),
                "news_nlp": round(sentiment_score * 2.0, 2),
            },
            "sparkline": [round(float(x), 2) for x in closes[-30:]],
        }

    def scan_universe(
        self,
        portfolio_capital: float = 1_000_000.0,
        risk_per_trade_pct: float = 1.0,
        seed_offset: int = 0,
        include_news: bool = True,
        universe_mode: str = "core",
    ) -> dict:
        specs = get_alpha_universe_specs(universe_mode)

        def _eval_one(spec: dict) -> dict:
            return self.analyze_symbol(
                spec,
                portfolio_capital=portfolio_capital,
                risk_per_trade_pct=risk_per_trade_pct,
                seed_offset=seed_offset,
                include_news=include_news,
            )

        if self.prefer_live and len(specs) > 12:
            with ThreadPoolExecutor(max_workers=6) as pool:
                signals = list(pool.map(_eval_one, specs))
        else:
            signals = [_eval_one(spec) for spec in specs]

        signals.sort(key=lambda s: abs(s["alpha_zscore"]), reverse=True)

        top_buys = [s for s in signals if s["side"] == "LONG"]
        top_sells = [s for s in signals if s["side"] == "SHORT"]
        neutrals = [s for s in signals if s["side"] == "NEUTRAL"]
        high_pot = [s for s in signals if s.get("tier") == "HIGH_POTENTIAL"]
        sources = sorted(list({s["data_source"] for s in signals}))

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "universe_mode": universe_mode,
            "data_sources": sources,
            "portfolio_capital": portfolio_capital,
            "risk_per_trade_pct": risk_per_trade_pct,
            "summary": {
                "total_scanned": len(signals),
                "high_potential_count": len(high_pot),
                "long_signals": len(top_buys),
                "short_signals": len(top_sells),
                "neutral_signals": len(neutrals),
                "top_pick": signals[0]["symbol"] if signals else None,
            },
            "signals": signals,
            "disclaimer": (
                "Quantitative research & systematic signal model. Financial markets are stochastic; "
                "no model is 100% accurate or guarantees future profits. Always verify liquidity and risk limits."
            ),
        }

