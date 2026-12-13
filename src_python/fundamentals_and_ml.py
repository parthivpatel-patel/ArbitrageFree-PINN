import math
import time
import numpy as np
from sklearn.linear_model import Ridge

from src_python.env_config import get_env
from src_python.institutional_feeds import _http_get_json, INSTITUTIONAL_FEEDS
from src_python.live_market_data import MARKET_DATA_HUB


_FUND_CACHE: dict[str, tuple[float, dict]] = {}


def _safe_float(val, default=None):
    try:
        if val in (None, "", "None", "-", "N/A"):
            return default
        return round(float(val), 3)
    except Exception:
        return default


def get_fundamentals_and_sec_filings(symbol: str) -> dict:
    """
    Pulls institutional valuation fundamentals from Alpha Vantage (OVERVIEW)
    and recent material corporate filings (8-K / 10-Q / 10-K) from SEC EDGAR.
    Cached for 30 minutes to respect free Alpha Vantage rate limits.
    """
    sym = symbol.upper()
    cached = _FUND_CACHE.get(sym)
    if cached is not None and (time.time() - cached[0]) < 1800:
        return cached[1]

    # 1. Alpha Vantage Company Overview
    av_key = get_env("ALPHA_VANTAGE_API_KEY")
    fundamentals = {"source": "UNAVAILABLE"}
    if av_key:
        url = f"https://www.alphavantage.co/query?function=OVERVIEW&symbol={sym}&apikey={av_key}"
        raw = _http_get_json(url, timeout=4.0)
        if isinstance(raw, dict) and raw.get("Symbol"):
            mcap = _safe_float(raw.get("MarketCapitalization"))
            fundamentals = {
                "source": "LIVE_ALPHA_VANTAGE",
                "name": raw.get("Name", sym),
                "sector": raw.get("Sector", "US Equity"),
                "industry": raw.get("Industry", ""),
                "market_cap_b": round(mcap / 1e9, 2) if mcap else None,
                "pe_trailing": _safe_float(raw.get("PERatio")),
                "pe_forward": _safe_float(raw.get("ForwardPE")),
                "peg_ratio": _safe_float(raw.get("PEGRatio")),
                "ev_to_ebitda": _safe_float(raw.get("EVToEBITDA")),
                "profit_margin_pct": round(float(raw["ProfitMargin"]) * 100.0, 1) if _safe_float(raw.get("ProfitMargin")) is not None else None,
                "operating_margin_pct": round(float(raw["OperatingMarginTTM"]) * 100.0, 1) if _safe_float(raw.get("OperatingMarginTTM")) is not None else None,
                "analyst_target": _safe_float(raw.get("AnalystTargetPrice")),
                "beta": _safe_float(raw.get("Beta")),
                "week_52_high": _safe_float(raw.get("52WeekHigh")),
                "week_52_low": _safe_float(raw.get("52WeekLow")),
            }

    # 2. SEC EDGAR Recent Material Filings (8-K, 10-Q, 10-K)
    filings = []
    ua = get_env("GIG_SEC_USER_AGENT", "ArbitrageFree-PINN research@example.com")
    sec_dir = _http_get_json("https://www.sec.gov/files/company_tickers.json", headers={"User-Agent": ua}, timeout=4.0)
    cik = None
    if isinstance(sec_dir, dict):
        for item in sec_dir.values():
            if str(item.get("ticker", "")).upper() == sym:
                cik = str(item.get("cik_str", "")).zfill(10)
                break

    if cik:
        sub = _http_get_json(f"https://data.sec.gov/submissions/CIK{cik}.json", headers={"User-Agent": ua}, timeout=4.0)
        recent = ((sub or {}).get("filings") or {}).get("recent") or {}
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        descs = recent.get("primaryDocDescription", [])
        items_list = recent.get("items", [])
        sec_item_labels = {
            "1.01": ("M&A / Material Agreement", "CATALYST"),
            "2.02": ("Earnings / Results of Ops", "CATALYST"),
            "4.02": ("Accounting Restatement", "CRITICAL"),
            "5.02": ("Executive / Board Change", "CATALYST"),
            "7.01": ("Reg FD Disclosure", "ROUTINE"),
            "8.01": ("Other Material Event", "ROUTINE"),
        }
        for idx_f, (f, dt, desc) in enumerate(zip(forms[:40], dates[:40], descs[:40])):
            if f in ("8-K", "10-Q", "10-K", "Form 4", "4"):
                raw_items = items_list[idx_f] if idx_f < len(items_list) else []
                item_tags = []
                severity = "ROUTINE"
                for code in (raw_items if isinstance(raw_items, list) else []):
                    lbl, sev = sec_item_labels.get(str(code), (f"Item {code}", "ROUTINE"))
                    item_tags.append(f"{code}: {lbl}")
                    if sev == "CRITICAL":
                        severity = "CRITICAL"
                    elif sev == "CATALYST" and severity != "CRITICAL":
                        severity = "CATALYST"
                filings.append({
                    "form": f,
                    "date": dt,
                    "description": ", ".join(item_tags) if item_tags else (desc or f),
                    "severity": severity,
                })
                if len(filings) >= 6:
                    break

    result = {
        "symbol": sym,
        "fundamentals": fundamentals,
        "sec_filings": filings,
        "has_recent_8k": any(f["form"] == "8-K" for f in filings[:3]),
    }
    _FUND_CACHE[sym] = (time.time(), result)
    return result


def get_candlestick_and_ridge_alpha(symbol: str, prefer_live: bool = True) -> dict:
    """
    Returns full OHLCV candlestick series + EMA9/21/50 for TradingView Lightweight Charts
    AND fits a causal Ridge Regression (L2 ML) adaptive factor model on rolling 5-day forward returns.
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    d = MARKET_DATA_HUB.get_ohlcv(symbol.upper(), n_days=180)
    closes = d["close"]
    highs = d["high"]
    lows = d["low"]
    vols = d["volume"]
    dates = d["dates"]

    # Approximate open from prior close for clean candlestick rendering if open not present
    opens = np.concatenate([[closes[0]], closes[:-1]])
    opens = np.clip(opens, lows, highs)

    def _ema(arr, span):
        a = 2.0 / (span + 1.0)
        out = np.empty_like(arr)
        out[0] = arr[0]
        for i in range(1, len(arr)):
            out[i] = a * arr[i] + (1.0 - a) * out[i - 1]
        return out

    ema9 = _ema(closes, 9)
    ema21 = _ema(closes, 21)
    ema50 = _ema(closes, 50)

    # Fit causal Ridge ML model on 5-day forward returns using 4 standardized features
    X_rows, y_rows = [], []
    for t in range(40, len(closes) - 5):
        r5 = closes[t] / closes[t - 5] - 1.0
        r20 = closes[t] / closes[t - 20] - 1.0
        ma20 = np.mean(closes[t - 19 : t + 1])
        std20 = np.std(closes[t - 19 : t + 1]) + 1e-6
        z20 = (closes[t] - ma20) / std20
        vol_z = vols[t] / (np.mean(vols[t - 19 : t + 1]) + 1e-6) - 1.0
        X_rows.append([r5 * 10.0, r20 * 5.0, -z20, np.clip(vol_z, -2.0, 2.0)])
        y_rows.append(closes[t + 5] / closes[t] - 1.0)

    ml_summary = {"predicted_5d_return_pct": 0.0, "ridge_weights": {}, "train_samples": len(X_rows)}
    if len(X_rows) >= 30:
        X = np.array(X_rows)
        y = np.array(y_rows)
        model = Ridge(alpha=10.0).fit(X, y)
        # Predict on latest bar
        t = len(closes) - 1
        x_now = np.array([[
            (closes[t] / closes[t - 5] - 1.0) * 10.0,
            (closes[t] / closes[t - 20] - 1.0) * 5.0,
            -(closes[t] - np.mean(closes[t - 19 : t + 1])) / (np.std(closes[t - 19 : t + 1]) + 1e-6),
            np.clip(vols[t] / (np.mean(vols[t - 19 : t + 1]) + 1e-6) - 1.0, -2.0, 2.0),
        ]])
        pred_5d = float(model.predict(x_now)[0]) * 100.0
        ml_summary = {
            "predicted_5d_return_pct": round(pred_5d, 2),
            "ridge_weights": {
                "mom_5d": round(float(model.coef_[0]), 4),
                "mom_20d": round(float(model.coef_[1]), 4),
                "mean_rev": round(float(model.coef_[2]), 4),
                "vol_flow": round(float(model.coef_[3]), 4),
            },
            "train_samples": len(X_rows),
        }

    candles = [
        {
            "time": dates[i] if "-" in dates[i] else i,
            "open": round(float(opens[i]), 2),
            "high": round(float(highs[i]), 2),
            "low": round(float(lows[i]), 2),
            "close": round(float(closes[i]), 2),
            "volume": int(vols[i]),
            "ema9": round(float(ema9[i]), 2),
            "ema21": round(float(ema21[i]), 2),
            "ema50": round(float(ema50[i]), 2),
        }
        for i in range(max(0, len(closes) - 120), len(closes))
    ]

    return {
        "symbol": symbol.upper(),
        "source": d["source"],
        "candles": candles,
        "ridge_ml": ml_summary,
    }
