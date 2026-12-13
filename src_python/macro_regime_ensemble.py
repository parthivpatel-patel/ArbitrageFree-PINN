import math
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import ElasticNet

from src_python.institutional_feeds import INSTITUTIONAL_FEEDS
from src_python.live_market_data import INSTITUTIONAL_UNIVERSE, MARKET_DATA_HUB
from src_python.risk_management import PortfolioRiskEngine


def evaluate_macro_regime_gate(prefer_live: bool = True) -> dict:
    """
    Live FRED Macro Regime Gate & Volatility-Targeting Exposure Scaler:
      - Uses live VIX, High-Yield Credit OAS, and 2s10s Treasury Yield Curve Slope.
      - Automatically scales gross risk deployment from 0.35x (crisis/stress) up to 1.00x (expansion).
    """
    macro = INSTITUTIONAL_FEEDS.get_live_macro_dashboard() if prefer_live else {
        "source": "MACRO_FALLBACK", "vix": 18.0, "hy_oas_pct": 3.4, "curve_2s10s_bps": 20.0, "sofr_pct": 4.25
    }
    vix = float(macro.get("vix", 18.0))
    hy_oas = float(macro.get("hy_oas_pct", 3.4))
    slope = float(macro.get("curve_2s10s_bps", 15.0))

    # Target annualized volatility = 14%; scale exposure down smoothly as VIX rises
    vol_target_mult = float(np.clip(14.0 / max(vix, 12.0), 0.35, 1.0))

    if vix >= 28.0 or hy_oas >= 5.0:
        regime = "STRESS_DEFENSIVE"
        exposure_mult = round(min(vol_target_mult, 0.45), 2)
        guidance = "High VIX / Credit Stress: Cut directional sizing to <=45%, favor Market-Neutral & Stat-Arb."
    elif vix >= 20.0 or hy_oas >= 3.7 or slope < 0.0:
        regime = "ELEVATED_VOL_CAUTION"
        exposure_mult = round(min(vol_target_mult, 0.70), 2)
        guidance = "Elevated Vol / Credit Caution: Vol-target gross sizing to ~60-70%, tighten ATR stops."
    else:
        regime = "RISK_ON_EXPANSION"
        exposure_mult = round(min(1.0, vol_target_mult), 2)
        guidance = "Benign Vol & Positive Curve: Full 1.0x systematic factor deployment permitted."

    return {
        "source": macro.get("source", "MACRO_FALLBACK"),
        "regime": regime,
        "exposure_multiplier": exposure_mult,
        "vix": vix,
        "hy_oas_pct": hy_oas,
        "curve_2s10s_bps": slope,
        "sofr_pct": macro.get("sofr_pct", 4.25),
        "guidance": guidance,
    }


def run_macro_gated_5d_ensemble(prefer_live: bool = True, initial_capital: float = 1_000_000.0) -> dict:
    """
    Cross-Sectional Rank-Normalized 5-Day Walk-Forward ElasticNet Ensemble:
      - Standardizes 4 causal factors cross-sectionally into [-1, +1] ranks each day (zero outlier distortion).
      - Trains rolling ElasticNet on strictly past 5-day forward returns (zero look-ahead).
      - Applies live FRED Macro Regime Volatility-Targeting multiplier to position sizing.
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    gate = evaluate_macro_regime_gate(prefer_live=prefer_live)

    symbols = [s["symbol"] for s in INSTITUTIONAL_UNIVERSE]
    series = {}
    min_len = 10**9
    for sym in symbols:
        d = MARKET_DATA_HUB.get_ohlcv(sym, n_days=252)
        series[sym] = d
        min_len = min(min_len, len(d["close"]))

    T = min_len
    N = len(symbols)
    closes = np.column_stack([series[s]["close"][-T:] for s in symbols])
    vols = np.column_stack([series[s]["volume"][-T:] for s in symbols])
    dates = series[symbols[0]]["dates"][-T:]

    # Build causal cross-sectional rank-normalized factor tensor [T x N x 4]
    F = np.zeros((T, N, 4))
    for t in range(45, T):
        raw = np.zeros((N, 4))
        for j in range(N):
            c = closes[:, j]
            v = vols[:, j]
            r5 = c[t] / c[t - 5] - 1.0
            r20 = c[t] / c[t - 20] - 1.0
            ma20 = np.mean(c[t - 19 : t + 1])
            std20 = np.std(c[t - 19 : t + 1]) + 1e-6
            z20 = -(c[t] - ma20) / std20
            rv20 = np.std(np.diff(np.log(c[t - 20 : t + 1]))) * math.sqrt(252.0) + 1e-6
            v_ratio = v[t] / (np.mean(v[t - 19 : t + 1]) + 1e-6)
            raw[j, 0] = r5 / (rv20 + 1e-6)
            raw[j, 1] = r20 / (rv20 + 1e-6)
            raw[j, 2] = z20
            raw[j, 3] = np.sign(r5) * min(2.0, v_ratio)

        # Cross-sectional rank normalize each factor to [-1, +1]
        for k in range(4):
            ranks = rankdata(raw[:, k])
            F[t, :, k] = 2.0 * (ranks - 1.0) / max(1, N - 1) - 1.0

    # Rolling 5-day walk-forward ElasticNet simulation (non-overlapping 5d steps)
    capital = float(initial_capital)
    equity = [capital]
    eq_dates = [dates[90]]
    step_rets = []
    ics = []
    mult = gate["exposure_multiplier"]
    cost_bps = 4.0 / 10_000.0

    t = 90
    while t < T - 6:
        # Train strictly on past window [t-45 .. t-6]
        X_tr, y_tr = [], []
        for s_t in range(max(45, t - 45), t - 5):
            fwd5 = closes[s_t + 5, :] / closes[s_t, :] - 1.0
            for j in range(N):
                X_tr.append(F[s_t, j, :])
                y_tr.append(fwd5[j])

        model = ElasticNet(alpha=0.002, l1_ratio=0.3, max_iter=500).fit(np.array(X_tr), np.array(y_tr))
        preds = model.predict(F[t, :, :])
        actual_fwd5 = closes[t + 5, :] / closes[t, :] - 1.0

        if np.std(preds) > 1e-8 and np.std(actual_fwd5) > 1e-8:
            ric, _ = spearmanr(preds, actual_fwd5)
            if not np.isnan(ric):
                ics.append(float(ric))

        # Dollar-neutral top-3 long / bottom-3 short scaled by FRED macro multiplier
        order = np.argsort(preds)
        short_idx = order[:3]
        long_idx = order[-3:]
        gross_ret = (np.mean(actual_fwd5[long_idx]) - np.mean(actual_fwd5[short_idx])) * 0.5 * mult
        net_ret = gross_ret - 2.0 * cost_bps * mult
        capital *= (1.0 + net_ret)
        equity.append(round(capital, 2))
        eq_dates.append(dates[t + 5])
        step_rets.append(float(net_ret))
        t += 5

    risk = PortfolioRiskEngine(confidence_level=0.99)
    metrics = risk.performance_metrics(step_rets, periods_per_year=50)

    return {
        "macro_gate": gate,
        "holding_horizon_days": 5,
        "total_return_pct": round((capital - initial_capital) / initial_capital * 100.0, 2),
        "mean_5d_rank_ic": round(float(np.mean(ics)) if ics else 0.0, 4),
        "sharpe": metrics["sharpe"],
        "max_drawdown_pct": round(metrics["max_drawdown"] * 100.0, 2),
        "win_rate_pct": round(metrics["win_rate"] * 100.0, 1),
        "dates": eq_dates,
        "equity_curve": equity,
    }
