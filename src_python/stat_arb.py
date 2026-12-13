import math
import numpy as np
from src_python.live_market_data import MARKET_DATA_HUB


DEFAULT_PAIRS = [
    ("NVDA", "AMD", "Semiconductors"),
    ("JPM", "GS", "Wall Street Banks"),
    ("META", "GOOGL", "Digital Ads / AI"),
    ("MSFT", "AAPL", "Mega-Cap Tech"),
    ("SPY", "QQQ", "US Equity Indices"),
    ("V", "MA", "Payment Networks"),
    ("AVGO", "QCOM", "Chips & Networking"),
    ("XOM", "CVX", "Integrated Energy"),
]


def _adf_tstat(series: np.ndarray) -> tuple[float, float]:
    """
    Computes the Augmented Dickey-Fuller (ADF) unit-root t-statistic on a spread series
    using OLS: delta_y_t = alpha + gamma * y_{t-1} + phi * delta_y_{t-1} + eps_t.
    Returns (t_stat, approx_pvalue) using MacKinnon (1994) critical thresholds.
    """
    y = np.asarray(series, dtype=float)
    if len(y) < 25:
        return 0.0, 1.0
    dy = np.diff(y)
    y_lag = y[1:-1]
    dy_lag = dy[:-1]
    target = dy[1:]

    X = np.column_stack([np.ones_like(y_lag), y_lag, dy_lag])
    coef, _, _, _ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ coef
    dof = max(1, len(target) - X.shape[1])
    sigma2 = float(np.sum(resid ** 2) / dof)
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se_gamma = math.sqrt(max(cov[1, 1], 1e-12))
    t_stat = float(coef[1] / se_gamma)

    # Approximate p-value from Engle-Granger / MacKinnon critical values (N~200)
    if t_stat < -3.90:
        pval = 0.005
    elif t_stat < -3.34:
        pval = 0.025
    elif t_stat < -3.04:
        pval = 0.05
    elif t_stat < -2.75:
        pval = 0.10
    elif t_stat < -2.20:
        pval = 0.25
    else:
        pval = min(0.95, max(0.30, 0.5 + 0.15 * t_stat))
    return round(t_stat, 3), round(pval, 4)


def _ou_half_life(spread: np.ndarray) -> float:
    """Estimates Ornstein-Uhlenbeck mean-reversion half-life in trading days."""
    s = np.asarray(spread, dtype=float)
    if len(s) < 15:
        return 99.0
    s_lag = s[:-1]
    ds = np.diff(s)
    X = np.column_stack([np.ones_like(s_lag), s_lag])
    coef, _, _, _ = np.linalg.lstsq(X, ds, rcond=None)
    lam = float(coef[1])
    if lam >= -1e-5:
        return 99.0
    hl = -math.log(2.0) / lam
    return round(float(np.clip(hl, 1.0, 99.0)), 1)


def _hurst_exponent(series: np.ndarray) -> float:
    """Computes variance-ratio Hurst exponent H (H < 0.5 => mean-reverting, H > 0.5 => trending)."""
    s = np.asarray(series, dtype=float)
    lags = [2, 4, 8, 16, 24]
    tau = []
    valid_lags = []
    for lag in lags:
        if lag < len(s) // 2:
            diff = s[lag:] - s[:-lag]
            std = float(np.std(diff))
            if std > 1e-12:
                tau.append(std)
                valid_lags.append(lag)
    if len(valid_lags) < 2:
        return 0.5
    slope = np.polyfit(np.log(valid_lags), np.log(tau), 1)[0]
    return round(float(np.clip(slope, 0.05, 0.95)), 3)


def analyze_cointegrated_pair(sym_a: str, sym_b: str, sector: str = "Custom Pair", prefer_live: bool = True) -> dict:
    """
    Institutional Statistical Arbitrage Analysis for pair (sym_a, sym_b):
      - OLS Hedge Ratio beta on log-prices: log(A) = alpha + beta * log(B) + spread
      - Engle-Granger ADF Cointegration test, OU Half-Life, and Hurst Exponent
      - Live Z-Score, Market-Neutral Signal (LONG A / SHORT B or SHORT A / LONG B),
        and exact Stop-Loss (+/-3.5 sigma) & Mean-Reversion Target (0.0 sigma)
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    da = MARKET_DATA_HUB.get_ohlcv(sym_a.upper(), n_days=180)
    db = MARKET_DATA_HUB.get_ohlcv(sym_b.upper(), n_days=180)

    n = min(len(da["close"]), len(db["close"]))
    ca = da["close"][-n:]
    cb = db["close"][-n:]
    dates = da["dates"][-n:]

    log_a = np.log(np.maximum(ca, 1e-6))
    log_b = np.log(np.maximum(cb, 1e-6))

    # OLS hedge ratio
    X = np.column_stack([np.ones_like(log_b), log_b])
    coef, _, _, _ = np.linalg.lstsq(X, log_a, rcond=None)
    alpha, beta = float(coef[0]), float(coef[1])
    spread = log_a - (alpha + beta * log_b)

    # Rolling 40-day z-score
    win = min(40, len(spread) - 1)
    mean_s = float(np.mean(spread[-win:]))
    std_s = float(np.std(spread[-win:], ddof=1) + 1e-9)
    z_series = (spread - mean_s) / std_s
    z_now = float(z_series[-1])

    adf_t, pval = _adf_tstat(spread)
    half_life = _ou_half_life(spread)
    hurst = _hurst_exponent(spread)
    corr = float(np.corrcoef(np.diff(log_a), np.diff(log_b))[0, 1])

    is_coint = pval <= 0.10 and half_life <= 35.0
    if z_now <= -1.75:
        signal = f"LONG {sym_a.upper()} / SHORT {sym_b.upper()}"
        side = "LONG_SPREAD"
    elif z_now >= 1.75:
        signal = f"SHORT {sym_a.upper()} / LONG {sym_b.upper()}"
        side = "SHORT_SPREAD"
    else:
        signal = "NEUTRAL (WAIT FOR ±1.75σ)"
        side = "NEUTRAL"

    return {
        "pair": f"{sym_a.upper()} / {sym_b.upper()}",
        "sym_a": sym_a.upper(),
        "sym_b": sym_b.upper(),
        "sector": sector,
        "spot_a": round(float(ca[-1]), 2),
        "spot_b": round(float(cb[-1]), 2),
        "hedge_ratio_beta": round(beta, 3),
        "correlation": round(corr, 3),
        "zscore": round(z_now, 2),
        "adf_tstat": adf_t,
        "coint_pvalue": pval,
        "is_cointegrated": is_coint,
        "ou_half_life_days": half_life,
        "hurst_exponent": hurst,
        "signal": signal,
        "side": side,
        "entry_band": "±1.75σ",
        "stop_band": "±3.50σ",
        "target_band": "0.00σ (Mean)",
        "dates": dates[-60:],
        "zscore_series": [round(float(z), 2) for z in z_series[-60:]],
    }


def scan_stat_arb_pairs(prefer_live: bool = True) -> dict:
    results = [analyze_cointegrated_pair(a, b, sec, prefer_live=prefer_live) for a, b, sec in DEFAULT_PAIRS]
    results.sort(key=lambda r: abs(r["zscore"]), reverse=True)
    return {
        "total_pairs": len(results),
        "actionable_pairs": sum(1 for r in results if r["side"] != "NEUTRAL"),
        "cointegrated_count": sum(1 for r in results if r["is_cointegrated"]),
        "pairs": results,
    }
