"""
v8.0 Institutional Financial ML & Anti-Overfitting Engine (López de Prado / Two Sigma / AQR Standard):
  1. Fixed-Width Window Fractional Differentiation (FFD) with ADF stationarity optimization.
  2. Information-Driven Dollar Bars.
  3. Symmetric CUSUM Structural Break Filter & Plug-In Shannon Entropy Regime.
  4. Triple-Barrier Labeling + Secondary Meta-Labeling Classifier + Continuous Bet Sizing.
  5. Combinatorial Purged Cross-Validation (CPCV, N=6, k=2 -> 15 paths) + Deflated Sharpe Ratio (DSR) + PBO.
  6. Cross-Sectional 7-Factor Style Model & OLS Beta/Vol Neutralization (Pure Idiosyncratic Alpha).
"""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import math
import numpy as np
from scipy.stats import kurtosis, norm, skew

from src_python.live_market_data import INSTITUTIONAL_UNIVERSE, MARKET_DATA_HUB


# ── 1. FRACTIONAL DIFFERENTIATION (FFD) ──────────────────────────────────────

def _ffd_weights(d: float, thresh: float = 1e-4, max_len: int = 80) -> np.ndarray:
    w = [1.0]
    k = 1
    while k < max_len:
        w_k = -w[-1] * (d - k + 1.0) / k
        if abs(w_k) < thresh:
            break
        w.append(w_k)
        k += 1
    return np.array(w[::-1], dtype=np.float64)


def apply_ffd(series: np.ndarray, d: float, thresh: float = 1e-4) -> np.ndarray:
    w = _ffd_weights(d, thresh=thresh)
    width = len(w)
    if len(series) <= width:
        return np.diff(series)
    out = np.empty(len(series) - width + 1, dtype=np.float64)
    for i in range(len(out)):
        out[i] = float(np.dot(w, series[i : i + width]))
    return out


def _adf_t_stat(y: np.ndarray) -> float:
    """Fast pure-NumPy Augmented Dickey-Fuller (1-lag) t-statistic for stationarity."""
    if len(y) < 25:
        return 0.0
    dy = np.diff(y)
    y_lag = y[1:-1]
    dy_lag = dy[:-1]
    target = dy[1:]
    X = np.column_stack([np.ones(len(target)), y_lag, dy_lag])
    try:
        beta, *_ = np.linalg.lstsq(X, target, rcond=None)
        resid = target - X @ beta
        s2 = float(np.dot(resid, resid)) / max(1, len(target) - 3)
        cov = s2 * np.linalg.pinv(X.T @ X)
        se = math.sqrt(max(1e-12, float(cov[1, 1])))
        return float(beta[1] / se)
    except Exception:
        return 0.0


def find_optimal_ffd_d(close: np.ndarray) -> dict:
    """Finds the minimum fractional differentiation order d* passing ADF 5% (-2.88) while maximizing memory."""
    log_p = np.log(np.maximum(close.astype(np.float64), 1e-6))
    best_d = 1.0
    best_adf = -99.0
    best_corr = 0.0
    best_series = np.diff(log_p)
    sweep = []

    for d in np.round(np.linspace(0.1, 1.0, 10), 2):
        ffd = apply_ffd(log_p, float(d))
        adf = _adf_t_stat(ffd)
        aligned_p = log_p[-len(ffd) :]
        corr = float(np.corrcoef(aligned_p, ffd)[0, 1]) if np.std(ffd) > 1e-9 else 0.0
        stationary = adf <= -2.88
        sweep.append({"d": float(d), "adf_stat": round(adf, 3), "memory_corr": round(corr, 4), "stationary": stationary})
        if stationary and best_d == 1.0 and d < 1.0:
            best_d = float(d)
            best_adf = adf
            best_corr = corr
            best_series = ffd

    if best_d == 1.0:
        last = sweep[-1]
        best_adf = last["adf_stat"]
        best_corr = last["memory_corr"]
        best_series = apply_ffd(log_p, 1.0)

    return {
        "optimal_d": best_d,
        "adf_stat": round(best_adf, 3),
        "memory_corr": round(best_corr, 4),
        "stationary_5pct": best_adf <= -2.88,
        "sweep": sweep,
        "series": best_series,
    }


# ── 2. INFORMATION-DRIVEN DOLLAR BARS ────────────────────────────────────────

def build_dollar_bars(close: np.ndarray, volume: np.ndarray, target_bars: int = 45) -> dict:
    dollar_vol = np.maximum(close * np.maximum(volume, 1.0), 1.0)
    total_dv = float(np.sum(dollar_vol))
    threshold = total_dv / max(10, target_bars)

    bar_closes = []
    acc = 0.0
    for c, dv in zip(close, dollar_vol):
        acc += float(dv)
        if acc >= threshold:
            bar_closes.append(float(c))
            acc = 0.0
    if len(bar_closes) < 5:
        bar_closes = [float(x) for x in close[-20:]]

    bar_rets = np.diff(np.log(np.maximum(np.array(bar_closes), 1e-6)))
    time_rets = np.diff(np.log(np.maximum(close, 1e-6)))
    return {
        "n_dollar_bars": len(bar_closes),
        "dollar_threshold_m": round(threshold / 1e6, 2),
        "dollar_bar_kurtosis": round(float(kurtosis(bar_rets, fisher=True)) if len(bar_rets) > 4 else 0.0, 3),
        "time_bar_kurtosis": round(float(kurtosis(time_rets, fisher=True)) if len(time_rets) > 4 else 0.0, 3),
    }


# ── 3. CUSUM STRUCTURAL BREAK FILTER & SHANNON ENTROPY ───────────────────────

def compute_cusum_and_entropy(returns: np.ndarray) -> dict:
    vol = float(np.std(returns[-60:])) if len(returns) >= 20 else float(np.std(returns))
    h = max(1e-4, 2.2 * vol)
    s_pos, s_neg = 0.0, 0.0
    events = []
    for i, r in enumerate(returns):
        s_pos = max(0.0, s_pos + float(r))
        s_neg = min(0.0, s_neg + float(r))
        if s_pos > h:
            s_pos = 0.0
            events.append((i, 1))
        elif s_neg < -h:
            s_neg = 0.0
            events.append((i, -1))

    # Normalized Plug-in Shannon Entropy over 3-quantile return symbols (rolling 60d)
    window = returns[-60:] if len(returns) >= 60 else returns
    if len(window) >= 12:
        q33, q66 = np.quantile(window, [0.33, 0.66])
        bins = np.where(window <= q33, 0, np.where(window <= q66, 1, 2))
        # Bigram transition entropy (captures serial predictability)
        pairs = bins[:-1] * 3 + bins[1:]
        counts = np.bincount(pairs, minlength=9).astype(np.float64)
        probs = counts[counts > 0] / np.sum(counts)
        ent = -float(np.sum(probs * np.log2(probs)))
        norm_ent = ent / math.log2(9.0)
    else:
        norm_ent = 0.85

    regime = "STRUCTURED_EDGE" if norm_ent < 0.86 else ("MODERATE_SIGNAL" if norm_ent < 0.94 else "HIGH_ENTROPY_NOISE")
    last_event_dir = events[-1][1] if events else 0
    days_since_break = (len(returns) - 1 - events[-1][0]) if events else len(returns)
    return {
        "cusum_threshold_pct": round(h * 100.0, 2),
        "structural_breaks_count": len(events),
        "days_since_last_break": int(days_since_break),
        "last_break_direction": "BULLISH_BREAK" if last_event_dir > 0 else ("BEARISH_BREAK" if last_event_dir < 0 else "NONE"),
        "normalized_entropy": round(norm_ent, 4),
        "predictability_regime": regime,
    }


# ── 4. TRIPLE-BARRIER LABELING + META-LABELING + CONTINUOUS BET SIZING ───────

def _fit_ridge_logistic(X: np.ndarray, y: np.ndarray, l2: float = 2.0, iters: int = 35) -> np.ndarray:
    """Fast Newton-Raphson L2-regularized logistic regression (zero extra deps, <1ms)."""
    n, d = X.shape
    Xb = np.column_stack([np.ones(n), X])
    w = np.zeros(d + 1, dtype=np.float64)
    reg = np.eye(d + 1) * l2
    reg[0, 0] = 1e-4
    for _ in range(iters):
        z = np.clip(Xb @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        W = np.maximum(p * (1.0 - p), 1e-5)
        grad = Xb.T @ (p - y) + reg @ w
        H = (Xb.T * W) @ Xb + reg
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        w -= step
        if float(np.linalg.norm(step)) < 1e-5:
            break
    return w


def _predict_proba(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    Xb = np.column_stack([np.ones(len(X)), X])
    return 1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -20.0, 20.0)))


def compute_triple_barrier_meta_labeling(symbol: str, prefer_live: bool = True) -> dict:
    """
    Full López de Prado Triple-Barrier + Meta-Labeling + Continuous Bet Sizing pipeline:
      - Computes optimal FFD(d*) feature, Dollar Bars, CUSUM & Entropy.
      - Labels historical primary signals via Triple-Barrier (Upper +2.0σ, Lower -1.5σ, Vertical 10d).
      - Trains an out-of-sample Meta-Labeling classifier predicting P(Primary Signal Wins).
      - Outputs live Meta-Probability, Continuous Bet Size, and Primary vs. Meta Precision lift.
    """
    sym = symbol.strip().upper()
    MARKET_DATA_HUB.prefer_live = prefer_live
    data = MARKET_DATA_HUB.get_ohlcv(sym, n_days=320)
    close = np.asarray(data["close"], dtype=np.float64)
    volume = np.asarray(data["volume"], dtype=np.float64)
    rets = np.diff(np.log(np.maximum(close, 1e-6)))

    ffd_info = find_optimal_ffd_d(close)
    dollar_info = build_dollar_bars(close, volume)
    cusum_info = compute_cusum_and_entropy(rets)

    # Build feature matrix & primary directional signal (EMA crossover + 10d momentum)
    horizon = 10
    n = len(close)
    feats, meta_y, primary_sides, realized_rets = [], [], [], []
    ffd_series = ffd_info["series"]
    ffd_offset = n - len(ffd_series)

    for i in range(40, n - horizon):
        win_r = rets[i - 20 : i]
        vol = max(0.005, float(np.std(win_r)))
        mom_10 = float(np.log(close[i] / close[i - 10]))
        mom_30 = float(np.log(close[i] / close[i - 30]))
        ma_ratio = float(close[i] / np.mean(close[i - 20 : i]) - 1.0)
        vol_z = float((volume[i] - np.mean(volume[i - 20 : i])) / (np.std(volume[i - 20 : i]) + 1e-6))
        ffd_val = float(ffd_series[i - ffd_offset]) if (i - ffd_offset) >= 0 else 0.0

        # Primary side: trend-following (+1 long, -1 short)
        side = 1 if (0.6 * mom_30 + 0.4 * mom_10) >= 0 else -1

        # Triple-Barrier Path Check over next `horizon` days
        pt_barrier = 2.0 * vol * math.sqrt(horizon / 2.0)
        sl_barrier = -1.5 * vol * math.sqrt(horizon / 2.0)
        entry = close[i]
        tb_outcome = 0
        final_r = side * (close[i + horizon] / entry - 1.0)
        for j in range(1, horizon + 1):
            path_r = side * (close[i + j] / entry - 1.0)
            if path_r >= pt_barrier:
                tb_outcome = 1
                final_r = path_r
                break
            if path_r <= sl_barrier:
                tb_outcome = -1
                final_r = path_r
                break
        if tb_outcome == 0:
            tb_outcome = 1 if final_r > 0 else -1

        feats.append([mom_10 / vol, mom_30 / vol, ma_ratio / vol, vol * 15.87, np.clip(vol_z, -3, 3), ffd_val])
        meta_y.append(1.0 if tb_outcome == 1 else 0.0)
        primary_sides.append(side)
        realized_rets.append(final_r)

    X = np.asarray(feats, dtype=np.float64)
    y = np.asarray(meta_y, dtype=np.float64)
    realized_rets = np.asarray(realized_rets, dtype=np.float64)

    # Standardize using train split only (purged 10-day embargo between train and OOS test)
    split = int(len(X) * 0.65)
    embargo = horizon
    X_tr, y_tr = X[: max(20, split - embargo)], y[: max(20, split - embargo)]
    X_te, y_te = X[split:], y[split:]
    r_te = realized_rets[split:]

    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0) + 1e-6
    X_tr_s = (X_tr - mu) / sd
    X_te_s = (X_te - mu) / sd

    w = _fit_ridge_logistic(X_tr_s, y_tr, l2=3.0)
    p_oos = _predict_proba(X_te_s, w)

    # Compare Primary vs. Meta-Labeled Filtered OOS precision & return
    primary_win_rate = float(np.mean(y_te) * 100.0) if len(y_te) else 50.0
    meta_mask = p_oos >= 0.55
    meta_win_rate = float(np.mean(y_te[meta_mask]) * 100.0) if np.sum(meta_mask) >= 3 else primary_win_rate
    primary_avg_ret = float(np.mean(r_te) * 100.0) if len(r_te) else 0.0
    meta_avg_ret = float(np.mean(r_te[meta_mask]) * 100.0) if np.sum(meta_mask) >= 3 else primary_avg_ret

    # Live current bar prediction + Continuous Bet Size (López de Prado Eq. 10.1)
    vol_now = max(0.005, float(np.std(rets[-20:])))
    mom_10_now = float(np.log(close[-1] / close[-11]))
    mom_30_now = float(np.log(close[-1] / close[-31]))
    ma_now = float(close[-1] / np.mean(close[-20:]) - 1.0)
    vol_z_now = float((volume[-1] - np.mean(volume[-20:])) / (np.std(volume[-20:]) + 1e-6))
    ffd_now = float(ffd_series[-1])
    live_side = "LONG" if (0.6 * mom_30_now + 0.4 * mom_10_now) >= 0 else "SHORT"
    x_live = (np.array([[mom_10_now / vol_now, mom_30_now / vol_now, ma_now / vol_now, vol_now * 15.87, np.clip(vol_z_now, -3, 3), ffd_now]]) - mu) / sd
    p_live = float(np.clip(_predict_proba(x_live, w)[0], 0.05, 0.95))

    z_bet = (p_live - 0.5) / math.sqrt(max(1e-6, p_live * (1.0 - p_live)))
    bet_size = max(0.0, min(1.0, 2.0 * float(norm.cdf(z_bet)) - 1.0))
    if cusum_info["predictability_regime"] == "HIGH_ENTROPY_NOISE":
        bet_size *= 0.5

    return {
        "symbol": sym,
        "spot": round(float(close[-1]), 2),
        "primary_side": live_side,
        "meta_win_probability_pct": round(p_live * 100.0, 1),
        "recommended_bet_size_pct": round(bet_size * 100.0, 1),
        "meta_action": "EXECUTE_SIZED" if p_live >= 0.55 else "FILTER_OUT_LOW_EDGE",
        "oos_primary_hit_rate_pct": round(primary_win_rate, 1),
        "oos_meta_hit_rate_pct": round(meta_win_rate, 1),
        "precision_lift_pct": round(meta_win_rate - primary_win_rate, 1),
        "oos_primary_avg_ret_pct": round(primary_avg_ret, 2),
        "oos_meta_avg_ret_pct": round(meta_avg_ret, 2),
        "triple_barrier_pt_pct": round(2.0 * vol_now * math.sqrt(horizon / 2.0) * 100.0, 2),
        "triple_barrier_sl_pct": round(1.5 * vol_now * math.sqrt(horizon / 2.0) * 100.0, 2),
        "ffd": {k: v for k, v in ffd_info.items() if k != "series"},
        "dollar_bars": dollar_info,
        "cusum_entropy": cusum_info,
    }


# ── 5. COMBINATORIAL PURGED CROSS-VALIDATION (CPCV) + DSR + PBO ──────────────

def _annualized_sharpe(r: np.ndarray) -> float:
    if len(r) < 5 or np.std(r) < 1e-9:
        return 0.0
    return float(np.mean(r) / np.std(r) * math.sqrt(252.0))


def run_cpcv_dsr_pbo(symbol: str, prefer_live: bool = True, n_groups: int = 6, k_test: int = 2) -> dict:
    """
    Combinatorial Purged Cross-Validation (CPCV, Bailey & López de Prado):
      - Evaluates 6 strategy parameterizations across all C(6, 2) = 15 purged & embargoed splits.
      - Computes Probability of Backtest Overfitting (PBO) and Deflated Sharpe Ratio (DSR).
    """
    sym = symbol.strip().upper()
    MARKET_DATA_HUB.prefer_live = prefer_live
    data = MARKET_DATA_HUB.get_ohlcv(sym, n_days=360)
    close = np.asarray(data["close"], dtype=np.float64)
    rets = np.diff(np.log(np.maximum(close, 1e-6)))

    # 6 candidate lookback momentum/mean-reversion strategies (M = 6 trials)
    lookbacks = [5, 10, 15, 20, 35, 50]
    strat_matrix = []
    for lb in lookbacks:
        sig = np.zeros_like(rets)
        for t in range(lb, len(rets)):
            sig[t] = 1.0 if close[t] > close[t - lb] else -1.0
        # 2 bps round-trip friction on signal flips
        flips = np.abs(np.diff(np.concatenate([[0.0], sig])))
        strat_matrix.append(sig * rets - flips * 0.0002)
    M_mat = np.column_stack(strat_matrix)  # [T x M]
    T, M = M_mat.shape

    # Partition T into N equal contiguous blocks
    blocks = np.array_split(np.arange(T), n_groups)
    embargo = 5
    oos_sharpes = []
    logits = []

    for test_ids in combinations(range(n_groups), k_test):
        test_set = set(test_ids)
        test_idx = np.concatenate([blocks[g] for g in test_ids])
        train_parts = []
        for g in range(n_groups):
            if g in test_set:
                continue
            b = blocks[g]
            # Purge/embargo edges touching any test block
            if (g + 1) in test_set and len(b) > embargo:
                b = b[:-embargo]
            if (g - 1) in test_set and len(b) > embargo:
                b = b[embargo:]
            if len(b) > 0:
                train_parts.append(b)
        train_idx = np.concatenate(train_parts)

        is_sharpes = np.array([_annualized_sharpe(M_mat[train_idx, m]) for m in range(M)])
        oos_s = np.array([_annualized_sharpe(M_mat[test_idx, m]) for m in range(M)])
        best_m = int(np.argmax(is_sharpes))
        best_oos = float(oos_s[best_m])
        oos_sharpes.append(best_oos)

        # Relative OOS rank omega in (0, 1) -> logit = ln(omega / (1 - omega))
        rank = float(np.sum(oos_s <= best_oos)) / (M + 1.0)
        rank = min(max(rank, 0.05), 0.95)
        logits.append(math.log(rank / (1.0 - rank)))

    pbo = float(np.mean(np.array(logits) <= 0.0))  # P(IS-best underperforms OOS median)
    best_overall = int(np.argmax([_annualized_sharpe(M_mat[:, m]) for m in range(M)]))
    best_r = M_mat[:, best_overall]
    sr_obs = _annualized_sharpe(best_r)
    sk = float(skew(best_r))
    ku = float(kurtosis(best_r, fisher=False))  # Pearson kurtosis (Normal = 3)

    # Bailey & López de Prado Deflated Sharpe Ratio (DSR)
    sr_std = float(np.std([_annualized_sharpe(M_mat[:, m]) for m in range(M)])) + 1e-6
    gamma_e = 0.5772156649
    sr_star = sr_std * ((1.0 - gamma_e) * norm.ppf(1.0 - 1.0 / M) + gamma_e * norm.ppf(1.0 - 1.0 / (M * math.e)))
    denom = math.sqrt(max(1e-6, (1.0 - sk * sr_obs + ((ku - 1.0) / 4.0) * (sr_obs ** 2)) / max(1, T - 1)))
    dsr_prob = float(norm.cdf((sr_obs - sr_star) / denom))

    verdict = (
        "INSTITUTIONAL_PASS" if (pbo < 0.35 and dsr_prob >= 0.75)
        else ("CAUTIOUS_WATCH" if pbo < 0.55 else "OVERFIT_REJECT")
    )

    return {
        "symbol": sym,
        "cpcv_splits": len(oos_sharpes),
        "n_trials_tested": M,
        "best_lookback_days": lookbacks[best_overall],
        "observed_sharpe": round(sr_obs, 3),
        "expected_max_noise_sharpe": round(float(sr_star), 3),
        "deflated_sharpe_prob_pct": round(dsr_prob * 100.0, 1),
        "pbo_overfit_prob_pct": round(pbo * 100.0, 1),
        "median_oos_sharpe": round(float(np.median(oos_sharpes)), 3),
        "oos_sharpe_paths": [round(float(x), 3) for x in oos_sharpes],
        "verdict": verdict,
    }


# ── 6. CROSS-SECTIONAL 7-FACTOR STYLE MODEL & OLS NEUTRALIZER ────────────────

def compute_cross_sectional_7factor_neutralizer(prefer_live: bool = True) -> dict:
    """
    Scores the 12-asset US universe across 7 institutional style factors
    (MOM 12-1, 5d Reversal, Low-Vol, Quality Sharpe, Liquidity, Market Beta, FFD Momentum)
    and runs cross-sectional OLS orthogonalization to isolate Pure Idiosyncratic Alpha.
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    symbols = [s["symbol"] for s in INSTITUTIONAL_UNIVERSE]

    def _fetch(sym: str):
        return sym, MARKET_DATA_HUB.get_ohlcv(sym, n_days=260)

    raw = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for sym, d in pool.map(_fetch, symbols):
            raw[sym] = d

    spy_close = np.asarray(raw["SPY"]["close"], dtype=np.float64)
    spy_rets = np.diff(np.log(np.maximum(spy_close, 1e-6)))

    rows = []
    for sym in symbols:
        c = np.asarray(raw[sym]["close"], dtype=np.float64)
        v = np.asarray(raw[sym]["volume"], dtype=np.float64)
        r = np.diff(np.log(np.maximum(c, 1e-6)))
        m_len = min(len(r), len(spy_rets), 120)
        cov_m = np.cov(r[-m_len:], spy_rets[-m_len:])
        beta = float(cov_m[0, 1] / (cov_m[1, 1] + 1e-9))

        mom_12_1 = float(c[-22] / c[max(0, len(c) - 252)] - 1.0) if len(c) > 30 else 0.0
        rev_5d = -float(c[-1] / c[-6] - 1.0) if len(c) > 6 else 0.0
        vol_60 = float(np.std(r[-60:]) * math.sqrt(252.0))
        low_vol = -vol_60
        quality = float(np.mean(r[-90:]) / (np.std(r[-90:]) + 1e-6) * math.sqrt(252.0))
        liq = math.log(max(1.0, float(np.mean(c[-20:] * v[-20:]))))
        ffd_val = float(apply_ffd(np.log(np.maximum(c, 1e-6)), 0.4)[-1])

        rows.append({
            "symbol": sym,
            "spot": round(float(c[-1]), 2),
            "beta": beta,
            "vol_60": vol_60,
            "mom_12_1": mom_12_1,
            "rev_5d": rev_5d,
            "low_vol": low_vol,
            "quality": quality,
            "liquidity": liq,
            "ffd_trend": ffd_val,
        })

    # Cross-sectional z-scoring
    keys = ["mom_12_1", "rev_5d", "low_vol", "quality", "liquidity", "ffd_trend"]
    Z = {}
    for k in keys:
        vals = np.array([row[k] for row in rows], dtype=np.float64)
        Z[k] = (vals - np.mean(vals)) / (np.std(vals) + 1e-6)

    raw_composite = (
        0.28 * Z["mom_12_1"]
        + 0.12 * Z["rev_5d"]
        + 0.15 * Z["low_vol"]
        + 0.25 * Z["quality"]
        + 0.08 * Z["liquidity"]
        + 0.12 * Z["ffd_trend"]
    )

    # Cross-sectional OLS Neutralization against Market Beta and Realized Volatility
    betas = np.array([row["beta"] for row in rows], dtype=np.float64)
    vols = np.array([row["vol_60"] for row in rows], dtype=np.float64)
    X_risk = np.column_stack([np.ones(len(rows)), betas, vols])
    coef, *_ = np.linalg.lstsq(X_risk, raw_composite, rcond=None)
    neutral_alpha = raw_composite - X_risk @ coef

    ranked = []
    for i, row in enumerate(rows):
        na = float(neutral_alpha[i])
        ranked.append({
            "symbol": row["symbol"],
            "spot": row["spot"],
            "beta_spy": round(row["beta"], 2),
            "ann_vol_pct": round(row["vol_60"] * 100.0, 1),
            "mom_z": round(float(Z["mom_12_1"][i]), 2),
            "quality_z": round(float(Z["quality"][i]), 2),
            "raw_score": round(float(raw_composite[i]), 3),
            "neutral_alpha_z": round(na, 3),
            "book_side": "LONG_IDIO" if na >= 0.45 else ("SHORT_IDIO" if na <= -0.45 else "NEUTRAL"),
        })

    ranked.sort(key=lambda x: x["neutral_alpha_z"], reverse=True)
    return {
        "n_universe": len(ranked),
        "beta_neutralized": True,
        "vol_neutralized": True,
        "top_long": ranked[0]["symbol"],
        "top_short": ranked[-1]["symbol"],
        "factors": ranked,
    }
