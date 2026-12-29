import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np

from src_python.env_config import get_env, provider_key_status


def _http_get_json(url: str, headers: dict | None = None, timeout: float = 4.0) -> dict | list | None:
    req_headers = {"User-Agent": "ArbitrageFree-PINN/3.0"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


class InstitutionalFeedsManager:
    """
    Unified multi-provider institutional data manager using user's configured keys in `.env`:
      - FRED: Live US Treasury Yield Curve (3M, 2Y, 10Y), SOFR, VIX, HY Credit OAS
      - Alpaca Markets: Live US Equities IEX quotes, historical OHLCV bars, paper trading
      - Finnhub: Live quotes, company news, earnings surprises
      - Polygon.io: Live market status & previous-day bars
      - Twelve Data: Multi-asset real-time quotes
      - Alpha Vantage: Company fundamentals & valuation multiples
      - Kraken & Coinbase: 24/7 Live L2 Crypto Orderbooks & Order-Book Imbalance (OBI)
      - SEC EDGAR: Recent 8-K / 10-Q / 10-K filings
    """

    def __init__(self, cache_ttl_sec: int = 120):
        self.cache_ttl_sec = cache_ttl_sec
        self._cache: dict[str, tuple[float, object]] = {}

    def _cached(self, key: str, loader):
        entry = self._cache.get(key)
        if entry is not None and (time.time() - entry[0]) < self.cache_ttl_sec:
            return entry[1]
        val = loader()
        self._cache[key] = (time.time(), val)
        return val

    # ── 1. FRED: Live Macro Yield Curve, SOFR, VIX, HY OAS ───────────────────
    def _fred_latest(self, series_id: str) -> tuple[float | None, str]:
        api_key = get_env("FRED_API_KEY")
        if not api_key:
            return None, ""
        url = (
            f"https://api.stlouisfed.org/fred/series/observations?"
            f"series_id={series_id}&api_key={api_key}&file_type=json&sort_order=desc&limit=5"
        )
        data = _http_get_json(url, timeout=4.0)
        if not data or "observations" not in data:
            return None, ""
        for obs in data["observations"]:
            val_str = obs.get("value", ".")
            if val_str not in (".", "", None):
                try:
                    return float(val_str), str(obs.get("date", ""))
                except ValueError:
                    continue
        return None, ""

    def get_live_macro_dashboard(self) -> dict:
        def _load():
            series_map = {
                "us_3m_pct": "DGS3MO",
                "us_2y_pct": "DGS2",
                "us_10y_pct": "DGS10",
                "sofr_pct": "SOFR",
                "vix": "VIXCLS",
                "hy_oas_pct": "BAMLH0A0HYM2",
            }
            out = {}
            dates = {}
            live_hits = 0
            for field, sid in series_map.items():
                val, dt = self._fred_latest(sid)
                if val is not None:
                    out[field] = round(val, 3)
                    dates[field] = dt
                    live_hits += 1

            # Fallbacks only for missing series
            us3m = out.get("us_3m_pct", 4.35)
            us2y = out.get("us_2y_pct", 4.15)
            us10y = out.get("us_10y_pct", 4.30)
            sofr = out.get("sofr_pct", us3m)
            vix = out.get("vix", 16.5)
            hy_oas = out.get("hy_oas_pct", 3.10)

            risk_free_rate = round((sofr if "sofr_pct" in out else us3m) / 100.0, 5)
            curve_2s10s_bps = round((us10y - us2y) * 100.0, 1)

            return {
                "source": "LIVE_FRED" if live_hits > 0 else "MACRO_FALLBACK",
                "live_series_count": live_hits,
                "risk_free_rate": risk_free_rate,
                "us_3m_pct": us3m,
                "us_2y_pct": us2y,
                "us_10y_pct": us10y,
                "sofr_pct": sofr,
                "curve_2s10s_bps": curve_2s10s_bps,
                "vix": vix,
                "hy_oas_pct": hy_oas,
                "as_of_dates": dates,
            }
        return self._cached("fred_macro", _load)

    # ── 2. Alpaca Markets: Live IEX Quote & Historical Bars ──────────────────
    def _alpaca_headers(self) -> dict:
        return {
            "APCA-API-KEY-ID": get_env("APCA_API_KEY_ID"),
            "APCA-API-SECRET-KEY": get_env("APCA_API_SECRET_KEY"),
        }

    def get_alpaca_bars(self, symbol: str, n_days: int = 260) -> dict | None:
        if not (get_env("APCA_API_KEY_ID") and get_env("APCA_API_SECRET_KEY")):
            return None
        end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(days=int(n_days * 1.55))
        params = urllib.parse.urlencode({
            "timeframe": "1Day",
            "start": start_dt.strftime("%Y-%m-%dT00:00:00Z"),
            "end": end_dt.strftime("%Y-%m-%dT23:59:59Z"),
            "limit": max(500, min(1500, int(n_days * 1.4))),
            "adjustment": "split",
            "feed": "iex",
        })
        url = f"https://data.alpaca.markets/v2/stocks/{symbol.upper()}/bars?{params}"
        data = _http_get_json(url, headers=self._alpaca_headers(), timeout=4.5)
        bars = (data or {}).get("bars") if isinstance(data, dict) else None
        if not bars or len(bars) < 60:
            return None
        bars = bars[-n_days:]
        return {
            "symbol": symbol.upper(),
            "dates": [b["t"][:10] for b in bars],
            "open": np.array([float(b.get("o", b["c"])) for b in bars], dtype=float),
            "close": np.array([float(b["c"]) for b in bars], dtype=float),
            "high": np.array([float(b["h"]) for b in bars], dtype=float),
            "low": np.array([float(b["l"]) for b in bars], dtype=float),
            "volume": np.array([float(b["v"]) for b in bars], dtype=float),
            "source": "LIVE_ALPACA_IEX",
        }

    def get_alpaca_latest_quote(self, symbol: str) -> dict | None:
        if not (get_env("APCA_API_KEY_ID") and get_env("APCA_API_SECRET_KEY")):
            return None
        url = f"https://data.alpaca.markets/v2/stocks/{symbol.upper()}/quotes/latest?feed=iex"
        data = _http_get_json(url, headers=self._alpaca_headers(), timeout=3.0)
        q = (data or {}).get("quote") if isinstance(data, dict) else None
        if not q:
            return None
        return {
            "symbol": symbol.upper(),
            "bid": float(q.get("bp", 0.0)),
            "ask": float(q.get("ap", 0.0)),
            "bid_size": int(q.get("bs", 0)),
            "ask_size": int(q.get("as", 0)),
            "timestamp": q.get("t", ""),
            "source": "LIVE_ALPACA_IEX",
        }

    def get_alpaca_options_chain(
        self,
        symbol: str,
        spot: float,
        rate: float = 0.045,
        include_puts: bool = False,
    ) -> dict | None:
        """
        Fetches live US equity options chain snapshots directly from Alpaca's native Options API
        (`data.alpaca.markets/v1beta1/options/snapshots/{symbol}`) with real Bid, Ask, IV, and Greeks.
        When `include_puts=True`, fetches both Calls and Puts for straddle, skew, and UOA analytics.
        """
        if not (get_env("APCA_API_KEY_ID") and get_env("APCA_API_SECRET_KEY")):
            return None
        sym = symbol.upper()
        cache_key = f"alp_opt:{sym}:{round(spot,1)}:{include_puts}"

        def _load():
            q_dict = {
                "strike_price_gte": f"{spot * (0.85 if include_puts else 0.82):.2f}",
                "strike_price_lte": f"{spot * (1.15 if include_puts else 1.18):.2f}",
                "limit": 100,
            }
            if not include_puts:
                q_dict["type"] = "call"
            params = urllib.parse.urlencode(q_dict)
            url = f"https://data.alpaca.markets/v1beta1/options/snapshots/{sym}?{params}"
            data = _http_get_json(url, headers=self._alpaca_headers(), timeout=5.0)
            snaps = (data or {}).get("snapshots") if isinstance(data, dict) else None
            if not isinstance(snaps, dict) or len(snaps) < 6:
                return None

            now_dt = datetime.now(timezone.utc)
            contracts = []
            for occ_sym, snap in snaps.items():
                # Parse standard 100-share OCC symbol: ROOT + YYMMDD + C/P + 8-digit strike (x1000)
                try:
                    if len(occ_sym) < 16 or occ_sym[:-15].strip().upper() != sym:
                        continue
                    suffix = occ_sym[-15:]
                    exp_str = f"20{suffix[0:2]}-{suffix[2:4]}-{suffix[4:6]}"
                    cp_char = suffix[6].upper()
                    opt_type = "put" if cp_char == "P" else "call"
                    if (not include_puts) and opt_type != "call":
                        continue
                    strike = int(suffix[7:15]) / 1000.0
                    exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    dte_days = max(0.5, (exp_dt - now_dt).total_seconds() / 86400.0 + 0.75)
                    tau = max(1.0 / 365.0, dte_days / 365.0)
                except Exception:
                    continue

                q = snap.get("latestQuote") or {}
                bid = float(q.get("bp") or 0.0)
                ask = float(q.get("ap") or 0.0)
                if bid <= 0.01 or ask <= bid:
                    lt = snap.get("latestTrade") or {}
                    px = float(lt.get("p") or 0.0)
                    if px <= 0.05:
                        continue
                    bid, ask = round(px * 0.985, 2), round(px * 1.015, 2)
                mid = 0.5 * (bid + ask)
                iv_raw = snap.get("impliedVolatility")
                iv_dec = float(iv_raw) if (iv_raw and 0.03 < float(iv_raw) < 4.0) else 0.25
                iv_pct = round(iv_dec * 100.0, 2)
                greeks = snap.get("greeks") or {}
                daily_bar = snap.get("dailyBar") or {}
                vol_trd = int(daily_bar.get("v") or (snap.get("latestTrade") or {}).get("s") or 10)

                contracts.append({
                    "contract_symbol": occ_sym,
                    "option_type": opt_type,
                    "expiry": exp_str,
                    "dte_days": round(dte_days, 2),
                    "maturity": round(tau, 4),
                    "maturity_yrs": round(tau, 4),
                    "strike": round(strike, 2),
                    "bid": round(bid, 2),
                    "ask": round(ask, 2),
                    "mid": round(mid, 2),
                    "mid_price": round(mid, 2),
                    "market_iv_pct": iv_pct,
                    "implied_vol": round(iv_dec, 4),
                    "delta": round(float(greeks.get("delta") or 0.0), 4),
                    "gamma": round(float(greeks.get("gamma") or 0.0), 5),
                    "vega": round(float(greeks.get("vega") or 0.0), 5),
                    "theta": round(float(greeks.get("theta") or 0.0), 5),
                    "volume": vol_trd,
                    "open_interest": max(25, int(daily_bar.get("n") or 250)),
                })

            if len(contracts) < 6:
                return None
            contracts.sort(key=lambda c: (c["maturity"], c["option_type"], c["strike"]))
            return {
                "symbol": sym,
                "spot": round(spot, 2),
                "rate": rate,
                "source": "LIVE_ALPACA_OPTIONS",
                "contracts": contracts[:100],
            }

        return self._cached(cache_key, _load)

    def get_intraday_vwap_orb(self, symbol: str) -> dict:
        """
        Pulls live 5-minute intraday bars from Alpaca IEX (most recent trading session)
        and computes Anchored VWAP, +/-1sigma & +/-2sigma VWAP bands, Relative Volume (RVOL),
        and Opening Range Breakout (ORB 30-min) levels.
        """
        sym = symbol.upper()

        def _load():
            bars = None
            source = "INTRADAY_UNAVAILABLE"
            if get_env("APCA_API_KEY_ID") and get_env("APCA_API_SECRET_KEY"):
                end_dt = datetime.now(timezone.utc)
                start_dt = end_dt - timedelta(days=5)
                params = urllib.parse.urlencode({
                    "timeframe": "5Min",
                    "start": start_dt.strftime("%Y-%m-%dT00:00:00Z"),
                    "end": end_dt.strftime("%Y-%m-%dT23:59:59Z"),
                    "limit": 300,
                    "feed": "iex",
                })
                url = f"https://data.alpaca.markets/v2/stocks/{sym}/bars?{params}"
                data = _http_get_json(url, headers=self._alpaca_headers(), timeout=4.0)
                raw = (data or {}).get("bars") if isinstance(data, dict) else None
                if raw and len(raw) >= 10:
                    # Isolate most recent trading session date
                    last_day = raw[-1]["t"][:10]
                    day_bars = [b for b in raw if b["t"][:10] == last_day]
                    bars = day_bars if len(day_bars) >= 6 else raw[-30:]
                    source = "LIVE_ALPACA_5MIN"

            if not bars:
                return {
                    "symbol": sym,
                    "source": source,
                    "vwap": None,
                    "vwap_upper_1s": None,
                    "vwap_lower_1s": None,
                    "orb_high": None,
                    "orb_low": None,
                    "rvol": 1.0,
                    "signal": "SESSION CLOSED / DAILY ONLY",
                    "bars_count": 0,
                }

            highs = np.array([float(b["h"]) for b in bars], dtype=float)
            lows = np.array([float(b["l"]) for b in bars], dtype=float)
            closes = np.array([float(b["c"]) for b in bars], dtype=float)
            vols = np.array([max(1.0, float(b["v"])) for b in bars], dtype=float)

            typical = (highs + lows + closes) / 3.0
            cum_pv = np.cumsum(typical * vols)
            cum_v = np.cumsum(vols)
            vwap_arr = cum_pv / np.maximum(cum_v, 1.0)
            vwap_now = float(vwap_arr[-1])
            vwap_var = float(np.sum(vols * (typical - vwap_now) ** 2) / max(float(np.sum(vols)), 1.0))
            vwap_std = float(np.sqrt(max(vwap_var, 1e-8)))

            # First 6 bars (30 minutes) = Opening Range Breakout (ORB)
            orb_n = min(6, len(bars))
            orb_high = float(np.max(highs[:orb_n]))
            orb_low = float(np.min(lows[:orb_n]))
            last_px = float(closes[-1])
            rvol = float(vols[-1] / (np.mean(vols) + 1e-6))

            if last_px > orb_high and last_px > vwap_now:
                sig = "BULLISH ORB + ABOVE VWAP"
            elif last_px < orb_low and last_px < vwap_now:
                sig = "BEARISH ORB + BELOW VWAP"
            elif last_px > vwap_now + vwap_std:
                sig = "EXTENDED ABOVE +1σ VWAP"
            elif last_px < vwap_now - vwap_std:
                sig = "OVERSOLD BELOW -1σ VWAP"
            else:
                sig = "BALANCED INSIDE VWAP VALUE"

            return {
                "symbol": sym,
                "source": source,
                "session_date": bars[-1]["t"][:10],
                "last_price": round(last_px, 2),
                "vwap": round(vwap_now, 2),
                "vwap_upper_1s": round(vwap_now + vwap_std, 2),
                "vwap_lower_1s": round(vwap_now - vwap_std, 2),
                "orb_high": round(orb_high, 2),
                "orb_low": round(orb_low, 2),
                "rvol": round(rvol, 2),
                "signal": sig,
                "bars_count": len(bars),
            }

        return self._cached(f"intraday_5m:{sym}", _load)

    # ── 3. Finnhub: Real-Time Quote, Company News & Earnings Surprises ───────
    def get_finnhub_quote(self, symbol: str) -> dict | None:
        key = get_env("FINNHUB_API_KEY")
        if not key:
            return None
        url = f"https://finnhub.io/api/v1/quote?symbol={symbol.upper()}&token={key}"
        data = _http_get_json(url, timeout=3.0)
        if not isinstance(data, dict) or not data.get("c"):
            return None
        return {
            "symbol": symbol.upper(),
            "price": float(data["c"]),
            "change_pct": float(data.get("dp") or 0.0),
            "high": float(data.get("h") or 0.0),
            "low": float(data.get("l") or 0.0),
            "source": "LIVE_FINNHUB",
        }

    def get_finnhub_news_and_earnings(self, symbol: str) -> dict | None:
        key = get_env("FINNHUB_API_KEY")
        if not key:
            return None

        def _load():
            sym = symbol.upper()
            today = datetime.now(timezone.utc)
            frm = (today - timedelta(days=7)).strftime("%Y-%m-%d")
            to = today.strftime("%Y-%m-%d")

            news_url = f"https://finnhub.io/api/v1/company-news?symbol={sym}&from={frm}&to={to}&token={key}"
            news_raw = _http_get_json(news_url, timeout=3.0)
            headlines = []
            if isinstance(news_raw, list):
                for item in news_raw[:8]:
                    if item.get("headline"):
                        headlines.append({
                            "title": str(item["headline"]).strip(),
                            "source_name": item.get("source", "Finnhub"),
                            "published": datetime.fromtimestamp(int(item.get("datetime", 0)), tz=timezone.utc).strftime("%Y-%m-%d"),
                        })

            earn_url = f"https://finnhub.io/api/v1/stock/earnings?symbol={sym}&limit=2&token={key}"
            earn_raw = _http_get_json(earn_url, timeout=3.0)
            last_surprise_pct = None
            if isinstance(earn_raw, list) and earn_raw:
                sp = earn_raw[0].get("surprisePercent")
                if sp is not None:
                    last_surprise_pct = round(float(sp), 2)

            if not headlines and last_surprise_pct is None:
                return None

            return {
                "symbol": sym,
                "source": "LIVE_FINNHUB",
                "headlines": headlines,
                "last_earnings_surprise_pct": last_surprise_pct,
            }

        return self._cached(f"finnhub_news:{symbol.upper()}", _load)

    def get_finnhub_earnings(self, symbol: str, limit: int = 12) -> list[dict]:
        key = get_env("FINNHUB_API_KEY")
        if not key:
            return []
        sym = symbol.upper()

        def _load():
            url = f"https://finnhub.io/api/v1/stock/earnings?symbol={sym}&limit={limit}&token={key}"
            raw = _http_get_json(url, timeout=3.5)
            return raw if isinstance(raw, list) else []

        return self._cached(f"fh_earn:{sym}:{limit}", _load)

    def get_finnhub_company_news(self, symbol: str, days: int = 14) -> list[dict]:
        key = get_env("FINNHUB_API_KEY")
        if not key:
            return []
        sym = symbol.upper()

        def _load():
            today = datetime.now(timezone.utc)
            frm = (today - timedelta(days=max(3, days))).strftime("%Y-%m-%d")
            to = today.strftime("%Y-%m-%d")
            url = f"https://finnhub.io/api/v1/company-news?symbol={sym}&from={frm}&to={to}&token={key}"
            raw = _http_get_json(url, timeout=3.5)
            return raw[:35] if isinstance(raw, list) else []

        return self._cached(f"fh_cnews:{sym}:{days}", _load)

    def get_finnhub_metrics_and_peers(self, symbol: str) -> dict:
        """
        Fetches Finnhub 133-metric fundamental snapshot, industry supply-chain peers,
        multi-month analyst recommendation revisions, price targets, and Form-4 insider MSPR.
        """
        key = get_env("FINNHUB_API_KEY")
        sym = symbol.upper()
        if not key:
            return {"source": "UNCONFIGURED", "metrics": {}, "peers": [], "insider_mspr": 0.0, "analyst": {}}

        def _load():
            met_raw = _http_get_json(f"https://finnhub.io/api/v1/stock/metric?symbol={sym}&metric=all&token={key}", timeout=4.0)
            m = ((met_raw or {}).get("metric") or {}) if isinstance(met_raw, dict) else {}

            peers_raw = _http_get_json(f"https://finnhub.io/api/v1/stock/peers?symbol={sym}&token={key}", timeout=3.0)
            peers = [str(p).upper() for p in (peers_raw if isinstance(peers_raw, list) else []) if str(p).upper() != sym and "." not in str(p)][:8]

            today_s = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            from_s = (datetime.now(timezone.utc) - timedelta(days=180)).strftime("%Y-%m-%d")
            ins_raw = _http_get_json(
                f"https://finnhub.io/api/v1/stock/insider-sentiment?symbol={sym}&from={from_s}&to={today_s}&token={key}",
                timeout=3.0,
            )
            ins_rows = ((ins_raw or {}).get("data") or []) if isinstance(ins_raw, dict) else []
            mspr_vals = [float(r.get("mspr", 0.0)) for r in ins_rows[-4:] if r.get("mspr") is not None]
            insider_mspr = round(float(np.mean(mspr_vals)), 2) if mspr_vals else 0.0
            insider_net_shares = sum(int(r.get("change", 0) or 0) for r in ins_rows[-4:])

            rec_raw = _http_get_json(f"https://finnhub.io/api/v1/stock/recommendation?symbol={sym}&token={key}", timeout=3.0)
            rec_list = rec_raw if isinstance(rec_raw, list) else []
            buy_pct_now, buy_pct_prev, n_analysts = 55.0, 55.0, 0
            if rec_list:
                def _bp(r):
                    sb, b = float(r.get("strongBuy", 0) or 0), float(r.get("buy", 0) or 0)
                    h = float(r.get("hold", 0) or 0)
                    s, ss = float(r.get("sell", 0) or 0), float(r.get("strongSell", 0) or 0)
                    tot = sb + b + h + s + ss
                    return ((sb + b) / tot * 100.0, int(tot)) if tot > 0 else (55.0, 0)
                buy_pct_now, n_analysts = _bp(rec_list[0])
                buy_pct_prev, _ = _bp(rec_list[min(2, len(rec_list) - 1)])

            pt_raw = _http_get_json(f"https://finnhub.io/api/v1/stock/price-target?symbol={sym}&token={key}", timeout=3.0)
            pt = pt_raw if isinstance(pt_raw, dict) else {}

            return {
                "source": "LIVE_FINNHUB_FUNDAMENTALS" if (m or rec_list) else "FALLBACK_METRICS",
                "metrics": {
                    "pe_ttm": m.get("peTTM") or m.get("peNormalizedAnnual"),
                    "pe_forward": m.get("forwardPE") or m.get("peExclExtraTTM"),
                    "peg": m.get("pegTTM"),
                    "ps_ttm": m.get("psTTM"),
                    "ev_ebitda": m.get("currentEv/freeCashFlowTTM"),
                    "rev_growth_q_yoy_pct": m.get("revenueGrowthQuarterlyYoy"),
                    "rev_growth_ttm_yoy_pct": m.get("revenueGrowthTTMYoy"),
                    "eps_growth_q_yoy_pct": m.get("epsGrowthQuarterlyYoy"),
                    "eps_growth_ttm_yoy_pct": m.get("epsGrowthTTMYoy"),
                    "gross_margin_ttm_pct": m.get("grossMarginTTM"),
                    "gross_margin_5y_pct": m.get("grossMargin5Y"),
                    "operating_margin_ttm_pct": m.get("operatingMarginTTM"),
                    "net_margin_ttm_pct": m.get("netProfitMarginTTM"),
                    "roe_ttm_pct": m.get("roeTTM"),
                    "roa_ttm_pct": m.get("roaTTM"),
                    "roic_ttm_pct": m.get("roiTTM"),
                    "current_ratio": m.get("currentRatioQuarterly"),
                    "debt_to_equity": m.get("totalDebt/totalEquityQuarterly"),
                    "high_52w": m.get("52WeekHigh"),
                    "low_52w": m.get("52WeekLow"),
                    "beta": m.get("beta"),
                },
                "peers": peers,
                "insider_mspr": insider_mspr,
                "insider_net_shares_4m": insider_net_shares,
                "analyst": {
                    "buy_pct_now": round(buy_pct_now, 1),
                    "buy_pct_3m_ago": round(buy_pct_prev, 1),
                    "revision_velocity_pts": round(buy_pct_now - buy_pct_prev, 2),
                    "n_analysts": n_analysts,
                    "target_mean": pt.get("targetMean"),
                    "target_high": pt.get("targetHigh"),
                    "target_low": pt.get("targetLow"),
                },
            }

        return self._cached(f"fh_met_peers:{sym}", _load)

    def _resolve_sec_cik(self, symbol: str) -> str | None:
        sym = symbol.upper()
        cik_map_entry = self._cache.get("sec_cik_map")
        if cik_map_entry is not None and (time.time() - cik_map_entry[0]) < 86400:
            return cik_map_entry[1].get(sym)
        ua = get_env("GIG_SEC_USER_AGENT", "Parthiv Patel parthiv142001@gmail.com")
        raw = _http_get_json("https://www.sec.gov/files/company_tickers.json", headers={"User-Agent": ua}, timeout=5.0)
        cmap = {}
        if isinstance(raw, dict):
            for entry in raw.values():
                t = str(entry.get("ticker", "")).upper().strip()
                c = entry.get("cik_str")
                if t and c is not None:
                    cmap[t] = str(c).zfill(10)
        self._cache["sec_cik_map"] = (time.time(), cmap)
        return cmap.get(sym)

    def get_sec_recent_filings(self, symbol: str, limit: int = 40) -> list[dict]:
        """Fetches recent SEC EDGAR filings (Form 4, 8-K with Item 2.02 timestamps, 10-Q, 10-K, 13D/13G)."""
        sym = symbol.upper()

        def _load():
            cik = self._resolve_sec_cik(sym)
            if not cik:
                return []
            ua = get_env("GIG_SEC_USER_AGENT", "Parthiv Patel parthiv142001@gmail.com")
            sub = _http_get_json(f"https://data.sec.gov/submissions/CIK{cik}.json", headers={"User-Agent": ua}, timeout=4.5)
            recent = (((sub or {}).get("filings") or {}).get("recent") or {}) if isinstance(sub, dict) else {}
            forms = recent.get("form") or []
            fdates = recent.get("filingDate") or []
            acc_dts = recent.get("acceptanceDateTime") or []
            items = recent.get("items") or []
            descs = recent.get("primaryDocDescription") or []
            out = []
            for i in range(min(len(forms), max(limit * 3, 120))):
                form = str(forms[i])
                fdate = str(fdates[i]) if i < len(fdates) else ""
                acc = str(acc_dts[i]) if i < len(acc_dts) else ""
                it = items[i] if i < len(items) and isinstance(items[i], list) else []
                desc = str(descs[i]) if i < len(descs) else form
                out.append({
                    "form": form,
                    "filing_date": fdate,
                    "acceptance_datetime": acc,
                    "items": [str(x) for x in it],
                    "description": f"{form} ({','.join(str(x) for x in it)})" if it else (desc or form),
                })
                if len(out) >= limit:
                    break
            return out

        return self._cached(f"sec_filings:{sym}:{limit}", _load)

    def get_sec_xbrl_supply_chain_and_demand(self, symbol: str) -> dict:
        """
        Extracts official US-GAAP quarterly fundamental & forensic accounting series directly from
        SEC EDGAR XBRL CompanyFacts (`data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json`):
          - Revenue YoY & QoQ Acceleration
          - Gross Margin Expansion/Compression (bps)
          - Supply-Chain Inventory-to-Sales Divergence (lean channel vs inventory glut)
          - Customer Demand & Backlog Velocity (Deferred Revenue / RPO + Receivables DSO drift)
          - Sloan Operating Accruals & Piotroski F-Score / Altman Z-Score inputs.
        """
        sym = symbol.upper()
        entry = self._cache.get(f"sec_xbrl:{sym}")
        if entry is not None and (time.time() - entry[0]) < 1800:
            return entry[1]

        cik = self._resolve_sec_cik(sym)
        if not cik:
            return {"source": "SEC_CIK_NOT_FOUND"}
        ua = get_env("GIG_SEC_USER_AGENT", "Parthiv Patel parthiv142001@gmail.com")
        raw = _http_get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", headers={"User-Agent": ua}, timeout=6.0)
        gaap = (((raw or {}).get("facts") or {}).get("us-gaap") or {}) if isinstance(raw, dict) else {}
        if not gaap:
            return {"source": "SEC_XBRL_UNAVAILABLE"}

        def _quarterly_flow(tag_candidates: list[str], is_balance_sheet: bool = False) -> list[tuple[str, float]]:
            best = []
            for tag in tag_candidates:
                node = gaap.get(tag)
                if not isinstance(node, dict):
                    continue
                usd_rows = ((node.get("units") or {}).get("USD") or [])
                seen_end = {}
                for r in usd_rows:
                    form = str(r.get("form", ""))
                    if form not in ("10-Q", "10-K"):
                        continue
                    end_d = str(r.get("end", ""))
                    start_d = str(r.get("start", ""))
                    val = r.get("val")
                    if not end_d or val is None:
                        continue
                    if not is_balance_sheet:
                        if not start_d:
                            continue
                        try:
                            d0 = datetime.strptime(start_d[:10], "%Y-%m-%d")
                            d1 = datetime.strptime(end_d[:10], "%Y-%m-%d")
                            days = (d1 - d0).days
                            if not (70 <= days <= 110):
                                continue
                        except Exception:
                            continue
                    seen_end[end_d] = float(val)
                series = sorted(seen_end.items(), key=lambda x: x[0])[-12:]
                if len(series) > len(best) and (not best or series[-1][0] >= best[-1][0]):
                    best = series
                if len(best) >= 6 and best[-1][0] >= "2025-01-01":
                    break
            return best

        rev = _quarterly_flow([
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
        ])
        gp = _quarterly_flow(["GrossProfit"])
        op_inc = _quarterly_flow(["OperatingIncomeLoss"])
        net_inc = _quarterly_flow(["NetIncomeLoss"])
        ocf = _quarterly_flow(["NetCashProvidedByUsedInOperatingActivities"], is_balance_sheet=True)
        inv = _quarterly_flow(["InventoryNet", "Inventories"], is_balance_sheet=True)
        ar = _quarterly_flow(["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"], is_balance_sheet=True)
        def_rev = _quarterly_flow([
            "ContractWithCustomerLiabilityCurrent",
            "DeferredRevenueCurrent",
            "ContractWithCustomerLiability",
        ], is_balance_sheet=True)
        assets = _quarterly_flow(["Assets"], is_balance_sheet=True)
        curr_assets = _quarterly_flow(["AssetsCurrent"], is_balance_sheet=True)
        curr_liab = _quarterly_flow(["LiabilitiesCurrent"], is_balance_sheet=True)
        lt_debt = _quarterly_flow(["LongTermDebtNoncurrent", "LongTermDebt"], is_balance_sheet=True)
        ret_earn = _quarterly_flow(["RetainedEarningsAccumulatedDeficit"], is_balance_sheet=True)
        liab_tot = _quarterly_flow(["Liabilities"], is_balance_sheet=True)

        # Free large raw XBRL payload immediately
        del raw, gaap

        def _yoy(s: list[tuple[str, float]], offset: int = 0) -> float | None:
            idx = len(s) - 1 - offset
            if idx < 1:
                return None
            try:
                dt_now = datetime.strptime(s[idx][0][:10], "%Y-%m-%d")
                for j in range(idx - 1, -1, -1):
                    dt_prev = datetime.strptime(s[j][0][:10], "%Y-%m-%d")
                    gap_days = (dt_now - dt_prev).days
                    if 325 <= gap_days <= 405 and abs(s[j][1]) > 1e3:
                        pct = (s[idx][1] - s[j][1]) / abs(s[j][1]) * 100.0
                        return float(np.clip(pct, -85.0, 185.0))
            except Exception:
                pass
            return None

        rev_yoy_now = _yoy(rev, 0)
        rev_yoy_prev = _yoy(rev, 1)
        rev_accel_pts = float(np.clip((rev_yoy_now - rev_yoy_prev), -60.0, 60.0)) if (rev_yoy_now is not None and rev_yoy_prev is not None) else 0.0
        inv_yoy = _yoy(inv, 0)
        ar_yoy = _yoy(ar, 0)
        def_rev_yoy = _yoy(def_rev, 0)

        gm_delta_bps = 0.0
        gm_now_pct = None
        if len(gp) >= 5 and len(rev) >= 5 and rev[-1][1] > 0 and rev[-5][1] > 0:
            gm_now_pct = gp[-1][1] / rev[-1][1] * 100.0
            gm_prev_pct = gp[-5][1] / rev[-5][1] * 100.0
            gm_delta_bps = (gm_now_pct - gm_prev_pct) * 100.0

        # Supply-chain divergence: Sales YoY - Inventory YoY (>0 = lean channel / tight supply; <0 = inventory bloat)
        inv_sales_spread_pct = (
            (rev_yoy_now - inv_yoy) if (rev_yoy_now is not None and inv_yoy is not None) else None
        )
        # Demand / backlog velocity: Deferred Revenue YoY - Revenue YoY (>0 = rising book-to-bill backlog!)
        backlog_spread_pct = (
            (def_rev_yoy - rev_yoy_now) if (def_rev_yoy is not None and rev_yoy_now is not None) else None
        )
        # Receivables DSO discipline: Revenue YoY - AR YoY (< -10% = channel stuffing risk)
        dso_discipline_pct = (
            (rev_yoy_now - ar_yoy) if (rev_yoy_now is not None and ar_yoy is not None) else None
        )

        tot_assets = assets[-1][1] if assets else None
        tot_assets_prev = assets[-5][1] if len(assets) >= 5 else (assets[-2][1] if len(assets) >= 2 else tot_assets)
        ni_last = net_inc[-1][1] if net_inc else None
        ocf_last = ocf[-1][1] if ocf else None
        # Note: OCF in 10-Q/10-K is often YTD cumulative; approximate quarterly if needed
        if len(ocf) >= 2 and ocf_last is not None and ni_last is not None and abs(ocf_last) > abs(ni_last) * 2.8:
            ocf_last = ocf_last * 0.35
        sloan_accrual = (
            ((ni_last - ocf_last) / max(1e6, abs(tot_assets)))
            if (ni_last is not None and ocf_last is not None and tot_assets)
            else 0.0
        )

        parsed = {
            "source": "LIVE_SEC_XBRL_GAAP",
            "latest_period": rev[-1][0] if rev else (assets[-1][0] if assets else "N/A"),
            "rev_yoy_pct": round(rev_yoy_now, 2) if rev_yoy_now is not None else None,
            "rev_accel_pts": round(rev_accel_pts, 2),
            "gross_margin_pct": round(gm_now_pct, 2) if gm_now_pct is not None else None,
            "gross_margin_delta_bps": round(gm_delta_bps, 1),
            "inventory_yoy_pct": round(inv_yoy, 2) if inv_yoy is not None else None,
            "inv_sales_lean_spread_pct": round(inv_sales_spread_pct, 2) if inv_sales_spread_pct is not None else None,
            "deferred_rev_yoy_pct": round(def_rev_yoy, 2) if def_rev_yoy is not None else None,
            "backlog_book_to_bill_spread_pct": round(backlog_spread_pct, 2) if backlog_spread_pct is not None else None,
            "dso_discipline_pct": round(dso_discipline_pct, 2) if dso_discipline_pct is not None else None,
            "sloan_accrual_ratio": round(float(sloan_accrual), 4),
            "raw_balance": {
                "total_assets": tot_assets,
                "total_assets_prev": tot_assets_prev,
                "current_assets": curr_assets[-1][1] if curr_assets else None,
                "current_assets_prev": curr_assets[-5][1] if len(curr_assets) >= 5 else None,
                "current_liab": curr_liab[-1][1] if curr_liab else None,
                "current_liab_prev": curr_liab[-5][1] if len(curr_liab) >= 5 else None,
                "lt_debt": lt_debt[-1][1] if lt_debt else 0.0,
                "lt_debt_prev": lt_debt[-5][1] if len(lt_debt) >= 5 else None,
                "retained_earnings": ret_earn[-1][1] if ret_earn else None,
                "total_liabilities": liab_tot[-1][1] if liab_tot else None,
                "operating_income_q": op_inc[-1][1] if op_inc else None,
                "net_income_q": ni_last,
                "ocf_q": ocf_last,
                "revenue_q": rev[-1][1] if rev else None,
                "revenue_q_prev": rev[-5][1] if len(rev) >= 5 else None,
                "gross_profit_q": gp[-1][1] if gp else None,
            },
        }
        self._cache[f"sec_xbrl:{sym}"] = (time.time(), parsed)
        return parsed

    def get_historical_earnings_events(self, symbol: str, limit: int = 12) -> list[dict]:
        """
        Resolves true historical earnings announcement dates, BMO/AMC timing, and EPS actual/estimate
        by fusing:
          1. Alpha Vantage `EARNINGS` (`reportedDate`, `reportTime`, `reportedEPS`, `estimatedEPS`, `surprisePercentage`)
          2. SEC EDGAR 8-K `Item 2.02` filing timestamps (exact BMO vs AMC release timestamp, zero rate limit)
          3. Finnhub `/stock/earnings` surprises.
        Cached for 30 minutes per symbol.
        """
        sym = symbol.upper()
        cached = self._cache.get(f"hist_earn_ev:{sym}")
        if cached is not None and (time.time() - cached[0]) < 1800:
            return cached[1][:limit]

        events = []
        av_key = get_env("ALPHA_VANTAGE_API_KEY")
        if av_key:
            raw = _http_get_json(
                f"https://www.alphavantage.co/query?function=EARNINGS&symbol={sym}&apikey={av_key}",
                timeout=5.0,
            )
            q_list = (raw or {}).get("quarterlyEarnings") if isinstance(raw, dict) else None
            if isinstance(q_list, list) and len(q_list) >= 3:
                for q in q_list[:16]:
                    rep_dt = str(q.get("reportedDate", ""))[:10]
                    if not rep_dt or rep_dt == "None":
                        continue
                    rtime = str(q.get("reportTime", "post-market")).lower()
                    timing = "BMO" if "pre" in rtime else "AMC"
                    try:
                        act = float(q["reportedEPS"]) if q.get("reportedEPS") not in (None, "None", "") else None
                        est = float(q["estimatedEPS"]) if q.get("estimatedEPS") not in (None, "None", "") else None
                        surp = float(q["surprisePercentage"]) if q.get("surprisePercentage") not in (None, "None", "") else 0.0
                    except Exception:
                        act, est, surp = None, None, 0.0
                    events.append({
                        "report_date": rep_dt,
                        "fiscal_period": str(q.get("fiscalDateEnding", rep_dt))[:10],
                        "timing": timing,
                        "actual": act,
                        "estimate": est,
                        "surprise_pct": round(surp, 2),
                        "source": "LIVE_ALPHA_VANTAGE_EARNINGS",
                    })

        # Fallback / supplement: pair SEC EDGAR 8-K Item 2.02 exact announcement dates with Finnhub EPS surprises
        if len(events) < 4:
            fh_surp = self.get_finnhub_earnings(sym, limit=12)
            filings = self.get_sec_recent_filings(sym, limit=80)
            sec_202 = [f for f in filings if f["form"] == "8-K" and "2.02" in f.get("items", [])]
            for idx, s in enumerate(fh_surp[:12]):
                period = str(s.get("period", ""))[:10]
                rep_dt = period
                timing = "AMC"
                if idx < len(sec_202):
                    rep_dt = sec_202[idx]["filing_date"]
                    acc = sec_202[idx].get("acceptance_datetime", "")
                    # acceptanceDateTime in SEC EDGAR is ET (e.g. 2026-10-29T16:08:12.000Z)
                    if "T" in acc:
                        try:
                            hr = int(acc.split("T")[1][:2])
                            timing = "BMO" if hr < 12 else "AMC"
                        except Exception:
                            timing = "AMC"
                events.append({
                    "report_date": rep_dt,
                    "fiscal_period": period,
                    "timing": timing,
                    "actual": s.get("actual"),
                    "estimate": s.get("estimate"),
                    "surprise_pct": round(float(s.get("surprisePercent") or 0.0), 2),
                    "source": "LIVE_SEC_8K_FINNHUB",
                })

        if events:
            self._cache[f"hist_earn_ev:{sym}"] = (time.time(), events)
        return events[:limit]

    # ── 4. Polygon.io & Alpaca Screener: Market Status & Live Market-Wide Movers ──
    def get_polygon_market_status(self) -> dict:
        def _load():
            key = get_env("POLYGON_API_KEY")
            if not key:
                return {"source": "UNCONFIGURED", "market": "unknown"}
            url = f"https://api.polygon.io/v1/marketstatus/now?apiKey={key}"
            data = _http_get_json(url, timeout=3.0)
            if isinstance(data, dict) and "market" in data:
                return {
                    "source": "LIVE_POLYGON",
                    "market": data.get("market", "unknown"),
                    "server_time": data.get("serverTime", ""),
                    "exchanges": data.get("exchanges", {}),
                }
            return {"source": "POLYGON_UNAVAILABLE", "market": "unknown"}
        return self._cached("polygon_status", _load)

    def get_live_market_movers(self, top: int = 20) -> list[dict]:
        """
        Discovers live market-wide top gainers, losers, and unusual-volume stocks beyond static watchlists:
          1. Alpaca Screener `/v1beta1/screener/stocks/movers` & `most-actives`
          2. Polygon Snapshot `/v2/snapshot/locale/us/markets/stocks/gainers` & `losers`
          3. Yahoo Finance Screener `day_gainers` & `most_actives`
        Filters strictly to clean, optionable US common equities (`price >= $5`, alphabetic 1-5 char ticker).
        """
        def _load():
            discovered: dict[str, dict] = {}

            def _add(sym_raw: str, name: str, price: float, chg_pct: float, vol: float, src: str):
                s = (sym_raw or "").strip().upper()
                if not s or not s.isalpha() or len(s) > 5 or price < 5.0:
                    return
                if s not in discovered or abs(chg_pct) > abs(discovered[s]["change_pct"]):
                    discovered[s] = {
                        "symbol": s,
                        "name": (name or s).strip(),
                        "price": round(float(price), 2),
                        "change_pct": round(float(chg_pct), 2),
                        "volume": float(vol or 0.0),
                        "discovery_source": src,
                    }

            # 1. Alpaca Screener Movers & Most Actives
            if get_env("APCA_API_KEY_ID") and get_env("APCA_API_SECRET_KEY"):
                mv = _http_get_json(
                    f"https://data.alpaca.markets/v1beta1/screener/stocks/movers?top={min(25, max(5, int(top)))}",
                    headers=self._alpaca_headers(),
                    timeout=3.5,
                )
                if isinstance(mv, dict):
                    for bucket in ("gainers", "losers"):
                        for row in mv.get(bucket) or []:
                            _add(
                                row.get("symbol", ""),
                                row.get("symbol", ""),
                                float(row.get("price") or 0.0),
                                float(row.get("percent_change") or 0.0),
                                float(row.get("volume") or 0.0),
                                "LIVE_ALPACA_MOVERS",
                            )
                act = _http_get_json(
                    f"https://data.alpaca.markets/v1beta1/screener/stocks/most-actives?top={min(20, max(5, int(top)))}",
                    headers=self._alpaca_headers(),
                    timeout=3.5,
                )
                if isinstance(act, dict):
                    for row in act.get("most_actives") or []:
                        _add(
                            row.get("symbol", ""),
                            row.get("symbol", ""),
                            float(row.get("price") or 10.0),
                            0.0,
                            float(row.get("volume") or 0.0),
                            "LIVE_ALPACA_MOST_ACTIVES",
                        )

            # 2. Polygon Snapshot Gainers/Losers
            poly_key = get_env("POLYGON_API_KEY")
            if poly_key and len(discovered) < top:
                for dir_tag in ("gainers", "losers"):
                    pdata = _http_get_json(
                        f"https://api.polygon.io/v2/snapshot/locale/us/markets/stocks/{dir_tag}?apiKey={poly_key}",
                        timeout=3.5,
                    )
                    if isinstance(pdata, dict):
                        for row in (pdata.get("tickers") or [])[:15]:
                            day = row.get("day") or {}
                            prev = row.get("prevDay") or {}
                            px = float(day.get("c") or prev.get("c") or 0.0)
                            _add(
                                row.get("ticker", ""),
                                row.get("ticker", ""),
                                px,
                                float(row.get("todaysChangePerc") or 0.0),
                                float(day.get("v") or 0.0),
                                "LIVE_POLYGON_SNAPSHOT",
                            )

            # 3. Yahoo Finance Predefined Day Gainers & Most Actives
            if len(discovered) < top:
                for scr in ("day_gainers", "most_actives"):
                    ydata = _http_get_json(
                        f"https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds={scr}&count=18",
                        timeout=3.5,
                    )
                    quotes = (((((ydata or {}).get("finance") or {}).get("result") or [{}])[0]).get("quotes") or []) if isinstance(ydata, dict) else []
                    for q in quotes:
                        _add(
                            q.get("symbol", ""),
                            q.get("shortName") or q.get("longName") or q.get("symbol", ""),
                            float(q.get("regularMarketPrice") or 0.0),
                            float(q.get("regularMarketChangePercent") or 0.0),
                            float(q.get("regularMarketVolume") or 0.0),
                            f"LIVE_YAHOO_{scr.upper()}",
                        )

            out = list(discovered.values())
            out.sort(key=lambda x: (abs(x["change_pct"]), x["volume"]), reverse=True)
            return out[: max(10, int(top) * 2)]

        return self._cached(f"live_mkt_movers:{top}", _load)

    # ── 5. Kraken & Coinbase: 24/7 Live Crypto L2 Orderbook & Imbalance ──────
    def get_crypto_l2_orderbooks(self) -> dict:
        def _load():
            pairs = [
                {"display": "BTC/USD", "kraken": "XXBTZUSD", "coinbase": "BTC-USD"},
                {"display": "ETH/USD", "kraken": "XETHZUSD", "coinbase": "ETH-USD"},
                {"display": "SOL/USD", "kraken": "SOLUSD", "coinbase": "SOL-USD"},
            ]
            books = []
            for p in pairs:
                # Primary: Kraken public L2 depth
                k_url = f"https://api.kraken.com/0/public/Depth?pair={p['kraken']}&count=10"
                k_data = _http_get_json(k_url, timeout=3.5)
                parsed = None
                if isinstance(k_data, dict) and k_data.get("result"):
                    book = next(iter(k_data["result"].values()))
                    bids = [(float(px), float(sz)) for px, sz, _ in book.get("bids", [])[:10]]
                    asks = [(float(px), float(sz)) for px, sz, _ in book.get("asks", [])[:10]]
                    if bids and asks:
                        best_bid, best_ask = bids[0][0], asks[0][0]
                        mid = 0.5 * (best_bid + best_ask)
                        spread_bps = (best_ask - best_bid) / mid * 10_000.0
                        bid_vol = sum(sz for _, sz in bids)
                        ask_vol = sum(sz for _, sz in asks)
                        obi = (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-12)
                        parsed = {
                            "pair": p["display"],
                            "exchange": "LIVE_KRAKEN_L2",
                            "best_bid": round(best_bid, 2),
                            "best_ask": round(best_ask, 2),
                            "mid": round(mid, 2),
                            "spread_bps": round(spread_bps, 2),
                            "bid_depth_10": round(bid_vol, 3),
                            "ask_depth_10": round(ask_vol, 3),
                            "orderbook_imbalance": round(obi, 3),
                            "flow_bias": "BUY PRESSURE" if obi > 0.15 else ("SELL PRESSURE" if obi < -0.15 else "BALANCED"),
                        }

                # Secondary: Coinbase Exchange public L2 orderbook
                if parsed is None:
                    cb_url = f"https://api.exchange.coinbase.com/products/{p['coinbase']}/book?level=2"
                    cb_data = _http_get_json(cb_url, timeout=3.5)
                    if isinstance(cb_data, dict) and cb_data.get("bids") and cb_data.get("asks"):
                        bids = [(float(b[0]), float(b[1])) for b in cb_data["bids"][:10]]
                        asks = [(float(a[0]), float(a[1])) for a in cb_data["asks"][:10]]
                        best_bid, best_ask = bids[0][0], asks[0][0]
                        mid = 0.5 * (best_bid + best_ask)
                        spread_bps = (best_ask - best_bid) / mid * 10_000.0
                        bid_vol = sum(sz for _, sz in bids)
                        ask_vol = sum(sz for _, sz in asks)
                        obi = (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-12)
                        parsed = {
                            "pair": p["display"],
                            "exchange": "LIVE_COINBASE_L2",
                            "best_bid": round(best_bid, 2),
                            "best_ask": round(best_ask, 2),
                            "mid": round(mid, 2),
                            "spread_bps": round(spread_bps, 2),
                            "bid_depth_10": round(bid_vol, 3),
                            "ask_depth_10": round(ask_vol, 3),
                            "orderbook_imbalance": round(obi, 3),
                            "flow_bias": "BUY PRESSURE" if obi > 0.15 else ("SELL PRESSURE" if obi < -0.15 else "BALANCED"),
                        }

                if parsed:
                    books.append(parsed)

            return {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "live_books": len(books),
                "orderbooks": books,
            }
        return self._cached("crypto_l2", _load)

    # ── 6. Universal US Stock Market Directory (SEC EDGAR 10,000+ + Finnhub) ─
    def _load_sec_tickers(self) -> list[dict]:
        def _load():
            ua = get_env("GIG_SEC_USER_AGENT", "ArbitrageFree-PINN research@example.com")
            data = _http_get_json(
                "https://www.sec.gov/files/company_tickers.json",
                headers={"User-Agent": ua},
                timeout=5.0,
            )
            items = []
            # Popular ETFs not listed in SEC corporate issuer filings
            popular_etfs = [
                ("SPY", "SPDR S&P 500 ETF Trust"), ("QQQ", "Invesco QQQ Trust"),
                ("IWM", "iShares Russell 2000 ETF"), ("DIA", "SPDR Dow Jones Industrial Average ETF"),
                ("TLT", "iShares 20+ Year Treasury Bond ETF"), ("GLD", "SPDR Gold Shares"),
                ("SLV", "iShares Silver Trust"), ("USO", "United States Oil Fund"),
                ("XLF", "Financial Select Sector SPDR"), ("XLK", "Technology Select Sector SPDR"),
                ("XLE", "Energy Select Sector SPDR"), ("XLV", "Health Care Select Sector SPDR"),
                ("SMH", "VanEck Semiconductor ETF"), ("SOXX", "iShares Semiconductor ETF"),
                ("ARKK", "ARK Innovation ETF"), ("VOO", "Vanguard S&P 500 ETF"),
                ("VTI", "Vanguard Total Stock Market ETF"), ("TQQQ", "ProShares UltraPro QQQ"),
                ("SQQQ", "ProShares UltraPro Short QQQ"), ("IBIT", "iShares Bitcoin Trust ETF"),
                ("HYG", "iShares iBoxx High Yield Corporate Bond ETF"), ("EEM", "iShares MSCI Emerging Markets ETF"),
            ]
            seen = set()
            for sym, name in popular_etfs:
                items.append({"symbol": sym, "name": name, "type": "ETF"})
                seen.add(sym)

            if isinstance(data, dict):
                for entry in data.values():
                    sym = str(entry.get("ticker", "")).upper().strip()
                    name = str(entry.get("title", "")).strip()
                    if sym and sym not in seen:
                        items.append({"symbol": sym, "name": name, "type": "US Equity"})
                        seen.add(sym)
            return items

        # Cache SEC directory for 24 hours
        entry = self._cache.get("sec_us_directory")
        if entry is not None and (time.time() - entry[0]) < 86400:
            return entry[1]
        val = _load()
        self._cache["sec_us_directory"] = (time.time(), val)
        return val

    def search_us_symbols(self, query: str, limit: int = 15) -> dict:
        q = query.strip().upper()
        directory = self._load_sec_tickers()
        if not q:
            return {"query": "", "total_universe": len(directory), "results": directory[:limit]}

        exact = []
        prefix = []
        contains = []
        for item in directory:
            sym = item["symbol"]
            name_u = item["name"].upper()
            if sym == q:
                exact.append(item)
            elif sym.startswith(q):
                prefix.append(item)
            elif q in sym or q in name_u:
                contains.append(item)
            if len(exact) + len(prefix) >= limit * 2:
                break

        results = (exact + prefix + contains)[:limit]

        # Supplement via live Finnhub symbol lookup if few matches
        if len(results) < 5:
            fh_key = get_env("FINNHUB_API_KEY")
            if fh_key:
                fh = _http_get_json(
                    f"https://finnhub.io/api/v1/search?q={urllib.parse.quote(q)}&token={fh_key}",
                    timeout=3.0,
                )
                seen = {r["symbol"] for r in results}
                for r in (fh or {}).get("result", []):
                    sym = str(r.get("symbol", "")).upper()
                    if sym and "." not in sym and ":" not in sym and sym not in seen:
                        results.append({"symbol": sym, "name": r.get("description", sym), "type": r.get("type", "US")})
                        seen.add(sym)
                        if len(results) >= limit:
                            break

        return {"query": q, "total_universe": len(directory), "results": results[:limit]}

    def get_provider_overview(self) -> dict:
        return {
            "configured_keys": provider_key_status(),
            "macro": self.get_live_macro_dashboard(),
            "market_status": self.get_polygon_market_status(),
            "crypto_l2": self.get_crypto_l2_orderbooks(),
        }


INSTITUTIONAL_FEEDS = InstitutionalFeedsManager(cache_ttl_sec=120)
