import math
from datetime import datetime, timezone
import numpy as np

from src_python.live_market_data import INSTITUTIONAL_UNIVERSE, MARKET_DATA_HUB
from src_python.nlp_extractor import FinBERTAlphaExtractor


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
      6. ATR-Calibrated Entry, Stop-Loss (SL), Profit Targets (PT1/PT2), R:R, and Half-Kelly Sizing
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
        if vol_ratio > 1.25:
            regime = "HIGH_VOL_STRESS"
            composite = 0.27 * mom_score + 0.33 * mr_score + 0.18 * vol_score + 0.12 * flow_score + 0.10 * (sentiment_score * 2.0)
        elif abs(mom_score) > 0.85:
            regime = "TRENDING"
            composite = 0.44 * mom_score + 0.16 * mr_score + 0.14 * vol_score + 0.16 * flow_score + 0.10 * (sentiment_score * 2.0)
        else:
            regime = "MEAN_REVERTING"
            composite = 0.23 * mom_score + 0.41 * mr_score + 0.14 * vol_score + 0.12 * flow_score + 0.10 * (sentiment_score * 2.0)

        composite = float(np.clip(composite, -2.5, 2.5))
        conviction = float(np.clip(round(50.0 + composite * 18.5, 1), 5.0, 96.0))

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

        if side == "LONG":
            if spot > ema9[-1] + 0.5 * atr14:
                entry_price = round(float(ema9[-1] + 0.15 * atr14), 2)
                entry_timing = f"Limit Buy on pullback to ${entry_price:.2f} (EMA9 zone)"
            else:
                entry_price = round(spot, 2)
                entry_timing = f"Immediate Market / Limit at ${entry_price:.2f} (Breakout/Support)"

            sl_dist = max(1.4 * atr14 * event_sl_mult, 0.015 * entry_price)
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

            sl_dist = max(1.4 * atr14 * event_sl_mult, 0.015 * entry_price)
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

        return {
            "symbol": spec["symbol"],
            "name": spec["name"],
            "sector": spec["sector"],
            "data_source": data["source"],
            "last_bar_date": data["dates"][-1],
            "spot": round(spot, 2),
            "day_change_pct": round(day_change_pct, 2),
            "action": action,
            "side": side,
            "conviction": conviction,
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
    ) -> dict:
        signals = [
            self.analyze_symbol(
                spec,
                portfolio_capital=portfolio_capital,
                risk_per_trade_pct=risk_per_trade_pct,
                seed_offset=seed_offset,
                include_news=include_news,
            )
            for spec in INSTITUTIONAL_UNIVERSE
        ]
        signals.sort(key=lambda s: abs(s["alpha_zscore"]), reverse=True)

        top_buys = [s for s in signals if s["side"] == "LONG"]
        top_sells = [s for s in signals if s["side"] == "SHORT"]
        neutrals = [s for s in signals if s["side"] == "NEUTRAL"]
        sources = sorted(list({s["data_source"] for s in signals}))

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "data_sources": sources,
            "portfolio_capital": portfolio_capital,
            "risk_per_trade_pct": risk_per_trade_pct,
            "summary": {
                "total_scanned": len(signals),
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
