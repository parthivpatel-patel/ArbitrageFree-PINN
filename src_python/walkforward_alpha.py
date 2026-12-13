import math
import numpy as np
from scipy.stats import spearmanr

from src_python.live_market_data import INSTITUTIONAL_UNIVERSE, MARKET_DATA_HUB
from src_python.risk_management import PortfolioRiskEngine


def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def run_walkforward_alpha_backtest(
    initial_capital: float = 1_000_000.0,
    holding_horizon: int = 10,
    fee_bps: float = 2.0,
    slippage_bps: float = 3.0,
    prefer_live: bool = True,
) -> dict:
    """
    Purged Walk-Forward Out-of-Sample Alpha Backtester (Zero Look-Ahead Bias).
    - Pulls historical daily OHLCV for the 12-ticker universe (LIVE Yahoo/Stooq or Heston fallback).
    - At each trading day t >= 65, computes strictly causal multi-factor alpha scores (using ONLY bars <= t).
    - Evaluates Information Coefficient (IC), Rank IC, Alpha Decay (1d/5d/10d/20d), and simulates
      ATR-calibrated Entry/SL/PT trade execution with transaction fees & slippage.
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    series = {}
    sources = set()
    min_len = 10**9

    for spec in INSTITUTIONAL_UNIVERSE:
        d = MARKET_DATA_HUB.get_ohlcv(spec["symbol"], n_days=252)
        series[spec["symbol"]] = d
        sources.add(d["source"])
        min_len = min(min_len, len(d["close"]))

    T = min_len
    symbols = list(series.keys())
    dates = series[symbols[0]]["dates"][-T:]

    # Align matrices [T x N]
    closes = np.column_stack([series[s]["close"][-T:] for s in symbols])
    highs = np.column_stack([series[s]["high"][-T:] for s in symbols])
    lows = np.column_stack([series[s]["low"][-T:] for s in symbols])
    volumes = np.column_stack([series[s]["volume"][-T:] for s in symbols])

    # Precompute strictly causal alpha score matrix [T x N]
    alpha_mat = np.zeros((T, len(symbols)))
    atr_mat = np.zeros((T, len(symbols)))

    for j in range(len(symbols)):
        c = closes[:, j]
        h = highs[:, j]
        l = lows[:, j]
        v = volumes[:, j]
        ema9 = _ema(c, 9)
        ema21 = _ema(c, 21)
        ema50 = _ema(c, 50)
        prev_c = np.concatenate([[c[0]], c[:-1]])
        tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))

        for t in range(65, T):
            atr14 = np.mean(tr[t - 13 : t + 1])
            atr_mat[t, j] = atr14
            rets = np.diff(np.log(c[t - 60 : t + 1]))
            rv20 = np.std(rets[-20:], ddof=1) * math.sqrt(252.0) + 1e-6
            rv60 = np.std(rets, ddof=1) * math.sqrt(252.0) + 1e-6

            ret20 = c[t] / c[t - 20] - 1.0
            ret60 = c[t] / c[t - 60] - 1.0
            trend = 1.0 if (ema9[t] > ema21[t] > ema50[t]) else (-1.0 if (ema9[t] < ema21[t] < ema50[t]) else 0.0)
            mom = np.clip((0.55 * ret20 + 0.45 * ret60) / (rv60 * math.sqrt(40 / 252)) + 0.45 * trend, -2.5, 2.5)

            ma20 = np.mean(c[t - 19 : t + 1])
            std20 = np.std(c[t - 19 : t + 1], ddof=1) + 1e-6
            bb_z = (c[t] - ma20) / std20
            mr = np.clip(-0.65 * bb_z, -2.5, 2.5)

            vol_ratio = rv20 / rv60
            vol_score = np.clip((1.05 - vol_ratio) * 2.0, -2.0, 2.0)

            vol_ma20 = np.mean(v[t - 19 : t + 1]) + 1e-6
            flow = np.clip(np.sign(c[t] - c[t - 5]) * min(2.0, max(0.0, v[t] / vol_ma20 - 0.5)), -2.0, 2.0)

            if vol_ratio > 1.25:
                comp = 0.30 * mom + 0.35 * mr + 0.20 * vol_score + 0.15 * flow
            elif abs(mom) > 0.85:
                comp = 0.48 * mom + 0.17 * mr + 0.15 * vol_score + 0.20 * flow
            else:
                comp = 0.25 * mom + 0.45 * mr + 0.15 * vol_score + 0.15 * flow
            alpha_mat[t, j] = comp

    # 1. Cross-sectional Information Coefficient (IC) & Alpha Decay across horizons
    decay = {}
    for hz in [1, 5, 10, 20]:
        ics = []
        rank_ics = []
        for t in range(65, T - hz):
            sig = alpha_mat[t, :]
            fwd = closes[t + hz, :] / closes[t, :] - 1.0
            if np.std(sig) > 1e-6 and np.std(fwd) > 1e-6:
                ics.append(float(np.corrcoef(sig, fwd)[0, 1]))
                ric, _ = spearmanr(sig, fwd)
                if not np.isnan(ric):
                    rank_ics.append(float(ric))
        decay[f"{hz}d"] = {
            "mean_ic": round(float(np.mean(ics)) if ics else 0.0, 4),
            "mean_rank_ic": round(float(np.mean(rank_ics)) if rank_ics else 0.0, 4),
            "ic_ir": round(float(np.mean(ics) / (np.std(ics) + 1e-9)) if len(ics) > 2 else 0.0, 3),
        }

    # 2. Walk-Forward Trade Simulation with Entry, Stop-Loss, Profit Target & Slippage
    capital = float(initial_capital)
    equity_curve = [capital]
    eq_dates = [dates[65]]
    daily_returns = []
    closed_trades = []
    total_cost_bps = (fee_bps + slippage_bps) / 10_000.0
    turnover_notional = 0.0

    # Rebalance every `holding_horizon` days (purged non-overlapping holding windows)
    t = 65
    while t < T - 2:
        step_end = min(T - 1, t + holding_horizon)
        scores = alpha_mat[t, :]
        # Select top 3 longs (score > 0.35) and top 2 shorts (score < -0.35)
        long_idx = [j for j in np.argsort(-scores) if scores[j] > 0.35][:3]
        short_idx = [j for j in np.argsort(scores) if scores[j] < -0.35][:2]
        active = [(j, 1.0) for j in long_idx] + [(j, -1.0) for j in short_idx]

        if not active:
            for d in range(t + 1, step_end + 1):
                equity_curve.append(round(capital, 2))
                eq_dates.append(dates[d])
                daily_returns.append(0.0)
            t = step_end
            continue

        alloc_per_leg = (capital * 0.85) / len(active)
        positions = []
        for j, side in active:
            entry = float(closes[t, j]) * (1.0 + side * slippage_bps / 10_000.0)
            atr = max(atr_mat[t, j], 0.01 * entry)
            sl = entry - side * 1.6 * atr
            pt = entry + side * 3.0 * 1.6 * atr
            shares = alloc_per_leg / entry
            turnover_notional += alloc_per_leg * 2.0
            positions.append({
                "j": j, "symbol": symbols[j], "side": side,
                "entry": entry, "sl": sl, "pt": pt, "shares": shares,
                "open": True, "exit_price": entry, "exit_reason": "HORIZON",
            })

        # Simulate daily path through [t+1 .. step_end]
        for d in range(t + 1, step_end + 1):
            day_pnl = 0.0
            for pos in positions:
                if not pos["open"]:
                    continue
                j = pos["j"]
                prev_px = float(closes[d - 1, j]) if d > t + 1 else pos["entry"]
                hi, lo, cl = float(highs[d, j]), float(lows[d, j]), float(closes[d, j])

                hit_exit = None
                if pos["side"] > 0:
                    if lo <= pos["sl"]:
                        hit_exit = (pos["sl"], "STOP_LOSS")
                    elif hi >= pos["pt"]:
                        hit_exit = (pos["pt"], "PROFIT_TARGET")
                else:
                    if hi >= pos["sl"]:
                        hit_exit = (pos["sl"], "STOP_LOSS")
                    elif lo <= pos["pt"]:
                        hit_exit = (pos["pt"], "PROFIT_TARGET")

                if hit_exit is not None:
                    exit_px, reason = hit_exit
                    day_pnl += pos["side"] * (exit_px - prev_px) * pos["shares"] - (exit_px * pos["shares"] * total_cost_bps)
                    pos["open"] = False
                    pos["exit_price"] = exit_px
                    pos["exit_reason"] = reason
                else:
                    day_pnl += pos["side"] * (cl - prev_px) * pos["shares"]
                    if d == step_end:
                        day_pnl -= cl * pos["shares"] * total_cost_bps
                        pos["open"] = False
                        pos["exit_price"] = cl
                        pos["exit_reason"] = "HORIZON"

            prev_cap = capital
            capital += day_pnl
            equity_curve.append(round(capital, 2))
            eq_dates.append(dates[d])
            daily_returns.append(float(day_pnl / max(prev_cap, 1.0)))

        for pos in positions:
            pnl = pos["side"] * (pos["exit_price"] - pos["entry"]) * pos["shares"]
            ret_pct = pos["side"] * (pos["exit_price"] / pos["entry"] - 1.0) * 100.0
            closed_trades.append({
                "symbol": pos["symbol"],
                "side": "LONG" if pos["side"] > 0 else "SHORT",
                "entry": round(pos["entry"], 2),
                "exit": round(pos["exit_price"], 2),
                "return_pct": round(ret_pct, 2),
                "pnl": round(pnl, 2),
                "exit_reason": pos["exit_reason"],
            })

        t = step_end

    risk = PortfolioRiskEngine(confidence_level=0.99)
    metrics = risk.performance_metrics(daily_returns)
    wins = [tr["pnl"] for tr in closed_trades if tr["pnl"] > 0]
    losses = [abs(tr["pnl"]) for tr in closed_trades if tr["pnl"] <= 0]
    profit_factor = round(sum(wins) / (sum(losses) + 1e-9), 2) if losses else 9.99
    trade_win_rate = round(len(wins) / max(1, len(closed_trades)) * 100.0, 1)

    # Deflated Sharpe Ratio approximation (penalizing multiple factor trials N=10)
    sr = metrics["sharpe"]
    n_obs = max(10, len(daily_returns))
    sr_benchmark = math.sqrt(2.0 * math.log(10.0) / (n_obs / 252.0 + 1.0)) * 0.25
    deflated_sharpe = round(float(sr - sr_benchmark), 3)

    return {
        "data_sources": sorted(list(sources)),
        "initial_capital": initial_capital,
        "final_capital": round(capital, 2),
        "total_return_pct": round((capital - initial_capital) / initial_capital * 100.0, 2),
        "total_trades": len(closed_trades),
        "trade_win_rate_pct": trade_win_rate,
        "profit_factor": profit_factor,
        "deflated_sharpe": deflated_sharpe,
        "annualized_turnover_x": round(turnover_notional / max(initial_capital, 1.0), 2),
        "metrics": metrics,
        "alpha_decay": decay,
        "dates": eq_dates,
        "equity_curve": equity_curve,
        "recent_trades": closed_trades[-12:],
    }
