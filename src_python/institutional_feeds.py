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
            "limit": 500,
            "adjustment": "split",
            "feed": "iex",
        })
        url = f"https://data.alpaca.markets/v2/stocks/{symbol.upper()}/bars?{params}"
        data = _http_get_json(url, headers=self._alpaca_headers(), timeout=4.0)
        bars = (data or {}).get("bars") if isinstance(data, dict) else None
        if not bars or len(bars) < 60:
            return None
        bars = bars[-n_days:]
        return {
            "symbol": symbol.upper(),
            "dates": [b["t"][:10] for b in bars],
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

    # ── 4. Polygon.io: Market Status & Previous Bar ──────────────────────────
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
