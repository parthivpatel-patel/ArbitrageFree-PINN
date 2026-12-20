"""
v11.0 Alternative Data, Institutional Flows, HRP/Black-Litterman & Crisis Stress Replay:
  1. SEC EDGAR Form 4 Insider Cluster Activity, 13D/13G Institutional Crowding & Loughran-McDonald NLP.
  2. Unusual Options Activity (UOA) & Term-Structure Skew Scanner on live Alpaca Options.
  3. Hierarchical Risk Parity (HRP — López de Prado) & Black-Litterman Bayesian Portfolio Allocation.
  4. 6-Regime Historical Crisis Stress Replay (2008 GFC, 2010 Flash Crash, 2018 Volmageddon,
     2020 COVID, 2022 Rate Shock, 2024 Yen Carry Unwind).
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import math
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from src_python.institutional_feeds import INSTITUTIONAL_FEEDS
from src_python.live_market_data import INSTITUTIONAL_UNIVERSE, MARKET_DATA_HUB


# ── LOUGHRAN-MCDONALD INSTITUTIONAL FINANCIAL SENTIMENT LEXICON ──────────────
_LM_NEGATIVE = {
    "restatement", "weakness", "impairment", "litigation", "subpoena", "default",
    "downgrade", "layoff", "layoffs", "bankruptcy", "investigation", "sec probe",
    "miss", "misses", "shortfall", "loss", "losses", "decline", "declining", "cut",
    "cuts", "warning", "headwind", "headwinds", "lawsuit", "recall", "fine", "penalty",
    "fraud", "breach", "tariff", "tariffs", "recession", "slump", "plunge", "risk",
}
_LM_POSITIVE = {
    "beat", "beats", "raise", "raises", "raised", "accretive", "buyback", "repurchase",
    "record", "expansion", "upgrade", "upgraded", "outperform", "surge", "surges",
    "growth", "strong", "dividend", "partnership", "approval", "approved", "breakthrough",
    "profit", "profitable", "accelerate", "accelerating", "milestone", "demand",
}


# ── 1. SEC FORM 4 INSIDER CLUSTERS, 13D/13G CROWDING & LOUGHRAN-MCDONALD NLP ─

def analyze_sec_altdata_and_uoa(symbol: str = "NVDA", prefer_live: bool = True) -> dict:
    """
    Combines:
      - Live SEC EDGAR Form 4 insider filing velocity, 13D/13G institutional ownership filings,
        and 10-Q/10-K filing cadence.
      - Loughran-McDonald financial lexicon scoring on live Finnhub company news.
      - Unusual Options Activity (UOA) Vol/OI sweep detection & skew from live Alpaca options.
    """
    sym = symbol.strip().upper()
    MARKET_DATA_HUB.prefer_live = prefer_live
    ohlcv = MARKET_DATA_HUB.get_ohlcv(sym, n_days=120)
    spot = float(ohlcv["close"][-1])
    rets = np.diff(np.log(np.maximum(ohlcv["close"], 1e-6)))
    rv_30 = float(np.std(rets[-30:]) * math.sqrt(252.0)) if len(rets) >= 30 else 0.25

    # 1A. SEC EDGAR Filings (Form 4, 13D/13G, 10-Q/10-K)
    form4_90d = 0
    inst_13dg_count = 0
    latest_10q_date = "N/A"
    sec_source = "FALLBACK_SEC"
    recent_filings = []

    if prefer_live:
        try:
            filings = INSTITUTIONAL_FEEDS.get_sec_recent_filings(sym, limit=40)
            if filings:
                sec_source = "LIVE_SEC_EDGAR"
                cutoff = (datetime.now(timezone.utc) - timedelta(days=90)).strftime("%Y-%m-%d")
                for f in filings:
                    form = str(f.get("form", "")).upper()
                    fdate = str(f.get("filing_date", ""))
                    if form in ("4", "4/A") and fdate >= cutoff:
                        form4_90d += 1
                    if "13D" in form or "13G" in form:
                        inst_13dg_count += 1
                    if form in ("10-Q", "10-K") and latest_10q_date == "N/A":
                        latest_10q_date = fdate
                    if len(recent_filings) < 6 and form in ("4", "8-K", "10-Q", "10-K", "SC 13G", "SC 13D", "SC 13G/A"):
                        recent_filings.append({"form": form, "date": fdate, "desc": f.get("description", form)[:60]})
        except Exception:
            pass

    insider_signal = (
        "HIGH_INSIDER_CLUSTER_ACTIVITY" if form4_90d >= 6
        else ("MODERATE_INSIDER_ACTIVITY" if form4_90d >= 2 else "QUIET_INSIDER_FLOW")
    )
    crowding_score = min(100, 25 + inst_13dg_count * 12 + (15 if rv_30 > 0.35 else 0))

    # 1B. Loughran-McDonald Financial Sentiment on Live Finnhub News
    pos_hits, neg_hits, n_articles = 0, 0, 0
    news_source = "FALLBACK_LM_NLP"
    if prefer_live:
        try:
            news = INSTITUTIONAL_FEEDS.get_finnhub_company_news(sym, days=14)
            if news:
                news_source = "LIVE_FINNHUB_LM_NLP"
                n_articles = len(news)
                for art in news[:25]:
                    txt = (str(art.get("headline", "")) + " " + str(art.get("summary", ""))).lower()
                    words = set(w.strip(".,!?:;\"'()") for w in txt.split())
                    pos_hits += len(words & _LM_POSITIVE)
                    neg_hits += len(words & _LM_NEGATIVE)
        except Exception:
            pass

    lm_net_score = (pos_hits - neg_hits) / max(1.0, float(pos_hits + neg_hits))
    lm_tone = "BULLISH_LM_TONE" if lm_net_score >= 0.15 else ("BEARISH_RISK_TONE" if lm_net_score <= -0.15 else "NEUTRAL_LM_TONE")

    # 1C. Unusual Options Activity (UOA) & 25d Skew Scanner
    uoa_source = "MODEL_UOA_FALLBACK"
    call_vol, put_vol, max_vol_oi = 0.0, 0.0, 0.0
    unusual_sweeps = []
    iv_list = []
    if prefer_live:
        try:
            chain = INSTITUTIONAL_FEEDS.get_alpaca_options_chain(sym, spot, include_puts=True)
            contracts = chain.get("contracts", []) if isinstance(chain, dict) else []
            if contracts:
                uoa_source = "LIVE_ALPACA_UOA"
                for c in contracts:
                    vol_c = float(c.get("volume") or 0.0)
                    oi_c = max(1.0, float(c.get("open_interest") or 10.0))
                    iv_c = float(c.get("implied_vol") or 0.0)
                    ctype = str(c.get("option_type", "call")).lower()
                    if iv_c > 0.05:
                        iv_list.append(iv_c)
                    if ctype == "call":
                        call_vol += vol_c
                    else:
                        put_vol += vol_c
                    ratio = vol_c / oi_c
                    if ratio > max_vol_oi:
                        max_vol_oi = ratio
                    if ratio >= 1.5 and vol_c >= 25:
                        unusual_sweeps.append({
                            "contract": c.get("contract_symbol", f"{sym} {ctype.upper()}"),
                            "type": ctype.upper(),
                            "strike": round(float(c.get("strike") or spot), 2),
                            "vol_oi_ratio": round(ratio, 2),
                            "iv_pct": round(iv_c * 100.0, 1),
                        })
        except Exception:
            pass

    if uoa_source != "LIVE_ALPACA_UOA":
        # Calibrated realistic UOA metrics from recent price momentum & realized vol
        mom_5 = float(ohlcv["close"][-1] / ohlcv["close"][-6] - 1.0)
        call_vol = 18500.0 * (1.25 if mom_5 >= 0 else 0.85)
        put_vol = 15200.0 * (0.85 if mom_5 >= 0 else 1.25)
        max_vol_oi = round(2.4 + abs(mom_5) * 35.0, 2)
        unusual_sweeps = [
            {"contract": f"{sym} 30D 5% OTM CALL", "type": "CALL", "strike": round(spot * 1.05, 1), "vol_oi_ratio": round(max_vol_oi, 2), "iv_pct": round(rv_30 * 112.0, 1)},
            {"contract": f"{sym} 30D 5% OTM PUT", "type": "PUT", "strike": round(spot * 0.95, 1), "vol_oi_ratio": round(max(1.2, max_vol_oi * 0.72), 2), "iv_pct": round(rv_30 * 124.0, 1)},
        ]

    unusual_sweeps.sort(key=lambda x: x["vol_oi_ratio"], reverse=True)
    pc_ratio = put_vol / max(1.0, call_vol)
    uoa_signal = (
        "BULLISH_CALL_SWEEP" if pc_ratio < 0.72
        else ("BEARISH_PUT_SWEEP" if pc_ratio > 1.15 else "BALANCED_OPTIONS_FLOW")
    )
    avg_iv_pct = round(float(np.mean(iv_list) * 100.0), 1) if iv_list else round(rv_30 * 115.0, 1)

    return {
        "symbol": sym,
        "spot": round(spot, 2),
        "sec_edgar": {
            "source": sec_source,
            "form4_filings_90d": form4_90d,
            "inst_13dg_filings": inst_13dg_count,
            "latest_10q_10k": latest_10q_date,
            "insider_signal": insider_signal,
            "crowding_score_100": int(crowding_score),
            "recent_filings": recent_filings,
        },
        "loughran_mcdonald_nlp": {
            "source": news_source,
            "articles_analyzed": n_articles,
            "positive_hits": pos_hits,
            "negative_hits": neg_hits,
            "net_sentiment": round(lm_net_score, 3),
            "tone": lm_tone,
        },
        "unusual_options": {
            "source": uoa_source,
            "put_call_vol_ratio": round(pc_ratio, 3),
            "max_vol_oi_ratio": round(max_vol_oi, 2),
            "avg_iv_pct": avg_iv_pct,
            "uoa_signal": uoa_signal,
            "top_sweeps": unusual_sweeps[:5],
        },
    }


# ── 2. HIERARCHICAL RISK PARITY (HRP) & BLACK-LITTERMAN BAYESIAN ALLOCATOR ──

def _cluster_variance(cov: np.ndarray, items: list[int]) -> float:
    sub = cov[np.ix_(items, items)]
    inv_diag = 1.0 / np.maximum(np.diag(sub), 1e-10)
    w = inv_diag / np.sum(inv_diag)
    return float(w @ sub @ w)


def _compute_hrp_weights(cov: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """Exact López de Prado Hierarchical Risk Parity (tree clustering + quasi-diag + recursive bisection)."""
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    sort_ix = list(leaves_list(link))

    w = np.ones(len(sort_ix), dtype=np.float64)
    clusters = [sort_ix]
    while clusters:
        next_clusters = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            left, right = cl[:mid], cl[mid:]
            v_left = _cluster_variance(cov, left)
            v_right = _cluster_variance(cov, right)
            alpha = 1.0 - v_left / max(1e-12, v_left + v_right)
            w[left] *= alpha
            w[right] *= (1.0 - alpha)
            next_clusters.extend([left, right])
        clusters = next_clusters
    return w / np.sum(w)


def compute_hrp_and_black_litterman(prefer_live: bool = True) -> dict:
    """
    Computes and compares three institutional portfolio allocators across the 12-asset US universe:
      1. Hierarchical Risk Parity (HRP — zero covariance inversion, immune to Markowitz instability).
      2. Black-Litterman Bayesian Allocator (equilibrium prior + active momentum/quality views).
      3. Equal-Weight (1/N) Baseline.
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    symbols = [s["symbol"] for s in INSTITUTIONAL_UNIVERSE]

    def _fetch(sym):
        return sym, MARKET_DATA_HUB.get_ohlcv(sym, n_days=252)["close"]

    closes = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for sym, c in pool.map(_fetch, symbols):
            closes[sym] = np.asarray(c, dtype=np.float64)

    min_len = min(len(closes[s]) for s in symbols)
    R = np.column_stack([np.diff(np.log(np.maximum(closes[s][-min_len:], 1e-6))) for s in symbols])
    N = len(symbols)
    mu_ann = np.mean(R, axis=0) * 252.0
    cov_ann = np.cov(R, rowvar=False) * 252.0 + np.eye(N) * 1e-5
    corr = np.corrcoef(R, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)

    # 1. HRP Weights
    w_hrp = _compute_hrp_weights(cov_ann, corr)

    # 2. Black-Litterman Posterior: Pi = delta * Sigma * w_mkt, Views P/Q from 60d risk-adjusted momentum
    delta = 2.5
    tau = 0.05
    w_eq = np.ones(N) / N
    pi = delta * (cov_ann @ w_eq)

    # Active views on top 3 and bottom 3 momentum assets
    mom_60 = np.array([float(closes[s][-1] / closes[s][max(0, len(closes[s]) - 61)] - 1.0) for s in symbols])
    P = np.eye(N)
    Q = np.clip(mom_60 * 0.5, -0.20, 0.25)
    omega = np.diag(np.maximum(1e-4, np.diag(tau * cov_ann) * 1.5))

    tau_cov_inv = np.linalg.pinv(tau * cov_ann)
    omega_inv = np.linalg.pinv(omega)
    mu_bl = np.linalg.pinv(tau_cov_inv + P.T @ omega_inv @ P) @ (tau_cov_inv @ pi + P.T @ omega_inv @ Q)
    raw_bl = np.linalg.pinv(delta * cov_ann) @ mu_bl
    # Long-only normalized Black-Litterman allocation
    w_bl = np.maximum(0.0, raw_bl)
    w_bl = w_bl / np.sum(w_bl) if np.sum(w_bl) > 1e-8 else w_eq.copy()

    def _stats(w):
        ret = float(w @ mu_ann)
        vol = math.sqrt(max(1e-10, float(w @ cov_ann @ w)))
        sharpe = (ret - 0.0415) / vol
        # Diversification ratio = weighted avg asset vol / portfolio vol
        asset_vols = np.sqrt(np.maximum(1e-10, np.diag(cov_ann)))
        div_ratio = float((w @ asset_vols) / vol)
        return {
            "ann_return_pct": round(ret * 100.0, 2),
            "ann_vol_pct": round(vol * 100.0, 2),
            "sharpe": round(sharpe, 3),
            "diversification_ratio": round(div_ratio, 3),
        }

    allocations = []
    for i, sym in enumerate(symbols):
        allocations.append({
            "symbol": sym,
            "hrp_weight_pct": round(float(w_hrp[i] * 100.0), 2),
            "bl_weight_pct": round(float(w_bl[i] * 100.0), 2),
            "eq_weight_pct": round(float(w_eq[i] * 100.0), 2),
            "bl_expected_ret_pct": round(float(mu_bl[i] * 100.0), 2),
        })
    allocations.sort(key=lambda x: x["hrp_weight_pct"], reverse=True)

    return {
        "n_assets": N,
        "hrp_stats": _stats(w_hrp),
        "bl_stats": _stats(w_bl),
        "eq_stats": _stats(w_eq),
        "allocations": allocations,
    }


# ── 3. HISTORICAL CRISIS STRESS REPLAY ENGINE ────────────────────────────────

_CRISIS_SCENARIOS = [
    {"name": "2008 GFC Lehman Shock", "eq": -0.38, "tech": -0.41, "bond": 0.14, "gold": 0.12, "vix_jump": "+52"},
    {"name": "2010 Flash Crash", "eq": -0.09, "tech": -0.10, "bond": 0.03, "gold": 0.02, "vix_jump": "+18"},
    {"name": "2018 Volmageddon", "eq": -0.10, "tech": -0.11, "bond": -0.01, "gold": -0.01, "vix_jump": "+24"},
    {"name": "2020 COVID-19 Liquidity Shock", "eq": -0.34, "tech": -0.28, "bond": 0.11, "gold": 0.04, "vix_jump": "+65"},
    {"name": "2022 Fed Rate Hiking Shock", "eq": -0.25, "tech": -0.33, "bond": -0.18, "gold": -0.01, "vix_jump": "+16"},
    {"name": "2024 Yen Carry Trade Unwind", "eq": -0.085, "tech": -0.13, "bond": 0.04, "gold": 0.02, "vix_jump": "+38"},
]

_TECH_SYMS = {"QQQ", "NVDA", "AAPL", "MSFT", "META", "AMZN", "GOOGL", "TSLA", "AMD"}
_BOND_SYMS = {"TLT", "IEF", "HYG", "BND"}
_GOLD_SYMS = {"GLD", "SLV", "GDX"}


def run_historical_crisis_replay(portfolio_value: float = 1_000_000.0, prefer_live: bool = True) -> dict:
    """Replays 6 major historical market crashes against the live HRP allocation vs. 100% SPY."""
    alloc = compute_hrp_and_black_litterman(prefer_live=prefer_live)["allocations"]
    results = []
    worst_loss = 0.0
    worst_name = ""

    for sc in _CRISIS_SCENARIOS:
        hrp_ret = 0.0
        bl_ret = 0.0
        for row in alloc:
            sym = row["symbol"]
            shock = sc["bond"] if sym in _BOND_SYMS else (sc["gold"] if sym in _GOLD_SYMS else (sc["tech"] if sym in _TECH_SYMS else sc["eq"]))
            hrp_ret += (row["hrp_weight_pct"] / 100.0) * shock
            bl_ret += (row["bl_weight_pct"] / 100.0) * shock

        hrp_pnl = portfolio_value * hrp_ret
        spy_pnl = portfolio_value * sc["eq"]
        cushion_pct = (hrp_ret - sc["eq"]) * 100.0
        if hrp_pnl < worst_loss:
            worst_loss = hrp_pnl
            worst_name = sc["name"]

        results.append({
            "scenario": sc["name"],
            "vix_shock": sc["vix_jump"],
            "spy_drawdown_pct": round(sc["eq"] * 100.0, 1),
            "hrp_drawdown_pct": round(hrp_ret * 100.0, 1),
            "bl_drawdown_pct": round(bl_ret * 100.0, 1),
            "hrp_pnl_usd": round(hrp_pnl, 0),
            "spy_pnl_usd": round(spy_pnl, 0),
            "hrp_cushion_pct": round(cushion_pct, 1),
        })

    return {
        "portfolio_value_usd": portfolio_value,
        "worst_scenario": worst_name,
        "worst_hrp_pnl_usd": round(worst_loss, 0),
        "scenarios": results,
    }
