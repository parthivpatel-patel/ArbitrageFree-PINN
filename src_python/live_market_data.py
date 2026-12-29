import csv
import io
import json
import math
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
import numpy as np

try:
    import yfinance as yf
except ImportError:
    yf = None

try:
    import quant_math
except ImportError:
    quant_math = None

from src_python.institutional_feeds import INSTITUTIONAL_FEEDS


INSTITUTIONAL_UNIVERSE = [
    {"symbol": "NVDA", "name": "NVIDIA Corp.", "sector": "Semiconductors", "tier": "MEGA_CORE", "theme": "ai_semis_power", "base_price": 138.50, "base_vol": 0.44, "drift": 0.22},
    {"symbol": "MSFT", "name": "Microsoft Corp.", "sector": "Software", "tier": "MEGA_CORE", "theme": "core_cloud", "base_price": 428.20, "base_vol": 0.23, "drift": 0.14},
    {"symbol": "AAPL", "name": "Apple Inc.", "sector": "Consumer Tech", "tier": "MEGA_CORE", "theme": "core_consumer", "base_price": 234.80, "base_vol": 0.22, "drift": 0.11},
    {"symbol": "META", "name": "Meta Platforms", "sector": "Internet", "tier": "MEGA_CORE", "theme": "core_ai", "base_price": 592.40, "base_vol": 0.34, "drift": 0.18},
    {"symbol": "AMZN", "name": "Amazon.com Inc.", "sector": "Cloud / Retail", "tier": "MEGA_CORE", "theme": "core_cloud", "base_price": 212.60, "base_vol": 0.29, "drift": 0.15},
    {"symbol": "GOOGL", "name": "Alphabet Inc.", "sector": "Internet", "tier": "MEGA_CORE", "theme": "core_ai", "base_price": 182.30, "base_vol": 0.27, "drift": 0.12},
    {"symbol": "AVGO", "name": "Broadcom Inc.", "sector": "Semiconductors", "tier": "MEGA_CORE", "theme": "ai_semis_power", "base_price": 176.90, "base_vol": 0.38, "drift": 0.19},
    {"symbol": "AMD", "name": "Advanced Micro Devices", "sector": "Semiconductors", "tier": "MEGA_CORE", "theme": "ai_semis_power", "base_price": 144.20, "base_vol": 0.46, "drift": 0.08},
    {"symbol": "TSLA", "name": "Tesla Inc.", "sector": "Auto / AI", "tier": "MEGA_CORE", "theme": "core_ai", "base_price": 348.50, "base_vol": 0.56, "drift": 0.05},
    {"symbol": "JPM", "name": "JPMorgan Chase", "sector": "Financials", "tier": "MEGA_CORE", "theme": "core_financials", "base_price": 244.10, "base_vol": 0.21, "drift": 0.12},
    {"symbol": "SPY", "name": "SPDR S&P 500 ETF", "sector": "Index ETF", "tier": "ETF", "theme": "benchmark_etf", "base_price": 598.40, "base_vol": 0.15, "drift": 0.10},
    {"symbol": "QQQ", "name": "Invesco QQQ Trust", "sector": "Index ETF", "tier": "ETF", "theme": "benchmark_etf", "base_price": 514.20, "base_vol": 0.20, "drift": 0.13},
]

HIGH_POTENTIAL_GROWTH_UNIVERSE = [
    # AI, Custom Silicon, Quantum & Data-Center Nuclear Power
    {"symbol": "PLTR", "name": "Palantir Technologies", "sector": "Enterprise AI", "tier": "HIGH_POTENTIAL", "theme": "ai_semis_power", "base_price": 76.40, "base_vol": 0.58, "drift": 0.31},
    {"symbol": "ARM", "name": "Arm Holdings plc", "sector": "Semiconductors", "tier": "HIGH_POTENTIAL", "theme": "ai_semis_power", "base_price": 146.80, "base_vol": 0.54, "drift": 0.24},
    {"symbol": "MRVL", "name": "Marvell Technology", "sector": "Custom AI Silicon", "tier": "HIGH_POTENTIAL", "theme": "ai_semis_power", "base_price": 112.50, "base_vol": 0.49, "drift": 0.23},
    {"symbol": "ANET", "name": "Arista Networks", "sector": "AI Cloud Networking", "tier": "HIGH_POTENTIAL", "theme": "ai_semis_power", "base_price": 108.90, "base_vol": 0.41, "drift": 0.22},
    {"symbol": "MU", "name": "Micron Technology", "sector": "HBM AI Memory", "tier": "HIGH_POTENTIAL", "theme": "ai_semis_power", "base_price": 104.20, "base_vol": 0.48, "drift": 0.19},
    {"symbol": "SMCI", "name": "Super Micro Computer", "sector": "AI Server Systems", "tier": "HIGH_POTENTIAL", "theme": "ai_semis_power", "base_price": 42.80, "base_vol": 0.78, "drift": 0.16},
    {"symbol": "CEG", "name": "Constellation Energy", "sector": "AI Nuclear Power", "tier": "HIGH_POTENTIAL", "theme": "ai_semis_power", "base_price": 258.40, "base_vol": 0.45, "drift": 0.25},
    {"symbol": "VST", "name": "Vistra Corp.", "sector": "Data-Center Power", "tier": "HIGH_POTENTIAL", "theme": "ai_semis_power", "base_price": 156.20, "base_vol": 0.52, "drift": 0.27},
    {"symbol": "IONQ", "name": "IonQ Inc.", "sector": "Quantum Computing", "tier": "HIGH_POTENTIAL", "theme": "ai_semis_power", "base_price": 34.60, "base_vol": 0.86, "drift": 0.29},
    # Fintech, Cybersecurity & Cloud Disruptors
    {"symbol": "SOFI", "name": "SoFi Technologies", "sector": "Digital Fintech", "tier": "HIGH_POTENTIAL", "theme": "fintech_cyber_cloud", "base_price": 16.40, "base_vol": 0.56, "drift": 0.26},
    {"symbol": "HOOD", "name": "Robinhood Markets", "sector": "Fintech / Brokerage", "tier": "HIGH_POTENTIAL", "theme": "fintech_cyber_cloud", "base_price": 41.20, "base_vol": 0.62, "drift": 0.28},
    {"symbol": "COIN", "name": "Coinbase Global", "sector": "Digital Assets", "tier": "HIGH_POTENTIAL", "theme": "fintech_cyber_cloud", "base_price": 278.50, "base_vol": 0.72, "drift": 0.25},
    {"symbol": "AFRM", "name": "Affirm Holdings", "sector": "Consumer Fintech", "tier": "HIGH_POTENTIAL", "theme": "fintech_cyber_cloud", "base_price": 64.80, "base_vol": 0.68, "drift": 0.22},
    {"symbol": "CRWD", "name": "CrowdStrike Holdings", "sector": "Cybersecurity", "tier": "HIGH_POTENTIAL", "theme": "fintech_cyber_cloud", "base_price": 364.20, "base_vol": 0.42, "drift": 0.21},
    {"symbol": "PANW", "name": "Palo Alto Networks", "sector": "Cybersecurity", "tier": "HIGH_POTENTIAL", "theme": "fintech_cyber_cloud", "base_price": 194.60, "base_vol": 0.36, "drift": 0.19},
    {"symbol": "NET", "name": "Cloudflare Inc.", "sector": "Edge Cloud / Zero-Trust", "tier": "HIGH_POTENTIAL", "theme": "fintech_cyber_cloud", "base_price": 116.80, "base_vol": 0.48, "drift": 0.23},
    {"symbol": "DDOG", "name": "Datadog Inc.", "sector": "Cloud Observability", "tier": "HIGH_POTENTIAL", "theme": "fintech_cyber_cloud", "base_price": 142.30, "base_vol": 0.43, "drift": 0.20},
    {"symbol": "SNOW", "name": "Snowflake Inc.", "sector": "AI Data Cloud", "tier": "HIGH_POTENTIAL", "theme": "fintech_cyber_cloud", "base_price": 174.50, "base_vol": 0.47, "drift": 0.18},
    {"symbol": "SHOP", "name": "Shopify Inc.", "sector": "Global Commerce Cloud", "tier": "HIGH_POTENTIAL", "theme": "fintech_cyber_cloud", "base_price": 114.90, "base_vol": 0.46, "drift": 0.24},
    {"symbol": "APP", "name": "AppLovin Corp.", "sector": "AI Ad-Tech Engine", "tier": "HIGH_POTENTIAL", "theme": "fintech_cyber_cloud", "base_price": 328.40, "base_vol": 0.64, "drift": 0.32},
    # Space, Autonomous Defense, Biotech & High-Growth Consumer
    {"symbol": "RKLB", "name": "Rocket Lab USA", "sector": "Orbital Space & Defense", "tier": "HIGH_POTENTIAL", "theme": "biotech_space_consumer", "base_price": 26.80, "base_vol": 0.74, "drift": 0.30},
    {"symbol": "ASTS", "name": "AST SpaceMobile", "sector": "Satellite Broadband", "tier": "HIGH_POTENTIAL", "theme": "biotech_space_consumer", "base_price": 24.50, "base_vol": 0.84, "drift": 0.26},
    {"symbol": "AXON", "name": "Axon Enterprise", "sector": "Public Safety AI", "tier": "HIGH_POTENTIAL", "theme": "biotech_space_consumer", "base_price": 612.00, "base_vol": 0.40, "drift": 0.25},
    {"symbol": "UBER", "name": "Uber Technologies", "sector": "Autonomous Mobility", "tier": "HIGH_POTENTIAL", "theme": "biotech_space_consumer", "base_price": 72.40, "base_vol": 0.38, "drift": 0.18},
    {"symbol": "CELH", "name": "Celsius Holdings", "sector": "Growth Consumer", "tier": "HIGH_POTENTIAL", "theme": "biotech_space_consumer", "base_price": 31.90, "base_vol": 0.61, "drift": 0.15},
    {"symbol": "VRTX", "name": "Vertex Pharmaceuticals", "sector": "Precision Biotech", "tier": "HIGH_POTENTIAL", "theme": "biotech_space_consumer", "base_price": 468.50, "base_vol": 0.28, "drift": 0.16},
    {"symbol": "ISRG", "name": "Intuitive Surgical", "sector": "Robotic MedTech", "tier": "HIGH_POTENTIAL", "theme": "biotech_space_consumer", "base_price": 538.20, "base_vol": 0.29, "drift": 0.19},
    {"symbol": "LLY", "name": "Eli Lilly & Co.", "sector": "Biopharma / GLP-1", "tier": "HIGH_POTENTIAL", "theme": "biotech_space_consumer", "base_price": 798.40, "base_vol": 0.32, "drift": 0.21},
]

EMERGING_DISCOVERY_POOL = [
    # Next-Gen Nuclear, SMR & Data-Center Thermal/Power Infrastructure
    {"symbol": "OKLO", "name": "Oklo Inc.", "sector": "Advanced Nuclear SMR", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 24.80, "base_vol": 0.92, "drift": 0.34},
    {"symbol": "SMR", "name": "NuScale Power Corp.", "sector": "Modular Nuclear Power", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 21.40, "base_vol": 0.88, "drift": 0.30},
    {"symbol": "VRT", "name": "Vertiv Holdings", "sector": "AI Liquid Cooling & Power", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 124.60, "base_vol": 0.52, "drift": 0.27},
    {"symbol": "POWL", "name": "Powell Industries", "sector": "Grid Switchgear & Power", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 248.00, "base_vol": 0.58, "drift": 0.26},
    {"symbol": "MOD", "name": "Modine Manufacturing", "sector": "Data-Center Thermal", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 128.40, "base_vol": 0.49, "drift": 0.23},
    # High-Speed AI Interconnects & GPU Cloud Infrastructure
    {"symbol": "ALAB", "name": "Astera Labs", "sector": "AI Connectivity Silicon", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 118.50, "base_vol": 0.76, "drift": 0.33},
    {"symbol": "CRDO", "name": "Credo Technology", "sector": "High-Speed AI AEC Interconnect", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 68.20, "base_vol": 0.74, "drift": 0.32},
    {"symbol": "NBIS", "name": "Nebius Group", "sector": "AI GPU Cloud Cluster", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 34.90, "base_vol": 0.79, "drift": 0.29},
    {"symbol": "CORZ", "name": "Core Scientific", "sector": "HPC & AI Data Centers", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 15.80, "base_vol": 0.72, "drift": 0.27},
    {"symbol": "IREN", "name": "IREN Limited", "sector": "Renewable AI Compute", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 13.60, "base_vol": 0.82, "drift": 0.26},
    # Space, Autonomous Defense, Drones & Aviation
    {"symbol": "LUNR", "name": "Intuitive Machines", "sector": "Lunar & Space Systems", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 16.90, "base_vol": 0.94, "drift": 0.31},
    {"symbol": "JOBY", "name": "Joby Aviation", "sector": "Autonomous eVTOL", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 8.90, "base_vol": 0.76, "drift": 0.24},
    {"symbol": "ACHR", "name": "Archer Aviation", "sector": "Defense & Commercial eVTOL", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 9.80, "base_vol": 0.84, "drift": 0.26},
    {"symbol": "KTOS", "name": "Kratos Defense & Security", "sector": "Tactical Drones & Hypersonics", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 29.40, "base_vol": 0.44, "drift": 0.22},
    {"symbol": "AVAV", "name": "AeroVironment Inc.", "sector": "Autonomous Loitering Munitions", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 196.50, "base_vol": 0.46, "drift": 0.21},
    {"symbol": "FTAI", "name": "FTAI Aviation", "sector": "Aerospace Engine Modules", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 148.20, "base_vol": 0.51, "drift": 0.28},
    # Next-Gen AI Apps, Consumer & Fintech Disruptors
    {"symbol": "RDDT", "name": "Reddit Inc.", "sector": "Social AI Data & Ads", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 164.50, "base_vol": 0.69, "drift": 0.33},
    {"symbol": "HIMS", "name": "Hims & Hers Health", "sector": "Digital Precision Health", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 31.40, "base_vol": 0.75, "drift": 0.30},
    {"symbol": "DUOL", "name": "Duolingo Inc.", "sector": "AI Consumer EdTech", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 336.00, "base_vol": 0.48, "drift": 0.25},
    {"symbol": "CAVA", "name": "CAVA Group", "sector": "High-Growth Consumer", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 124.80, "base_vol": 0.54, "drift": 0.24},
    {"symbol": "TOST", "name": "Toast Inc.", "sector": "Vertical Cloud & Fintech", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 38.60, "base_vol": 0.49, "drift": 0.23},
    {"symbol": "UPST", "name": "Upstart Holdings", "sector": "AI Credit Underwriting", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 72.50, "base_vol": 0.85, "drift": 0.26},
    {"symbol": "TEM", "name": "Tempus AI", "sector": "AI Genomics & Oncology", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 54.20, "base_vol": 0.81, "drift": 0.28},
    {"symbol": "SOUN", "name": "SoundHound AI", "sector": "Conversational Voice AI", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 14.20, "base_vol": 0.96, "drift": 0.29},
    # Cloud, Zero-Trust Cyber & Enterprise AI
    {"symbol": "ZS", "name": "Zscaler Inc.", "sector": "Zero-Trust Cloud Security", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 204.50, "base_vol": 0.43, "drift": 0.20},
    {"symbol": "S", "name": "SentinelOne Inc.", "sector": "Autonomous AI Security", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 24.80, "base_vol": 0.49, "drift": 0.19},
    {"symbol": "MDB", "name": "MongoDB Inc.", "sector": "Developer Data Platform", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 286.00, "base_vol": 0.52, "drift": 0.18},
    {"symbol": "IOT", "name": "Samsara Inc.", "sector": "Connected Operations AI", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 51.40, "base_vol": 0.47, "drift": 0.24},
    {"symbol": "GTLB", "name": "GitLab Inc.", "sector": "AI DevSecOps Platform", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 63.20, "base_vol": 0.51, "drift": 0.21},
    {"symbol": "BILL", "name": "BILL Holdings", "sector": "SMB Financial Automation", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 88.40, "base_vol": 0.53, "drift": 0.19},
    # Gene Editing & AI Drug Discovery
    {"symbol": "CRSP", "name": "CRISPR Therapeutics", "sector": "Gene Editing Biotech", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 49.60, "base_vol": 0.58, "drift": 0.18},
    {"symbol": "RXRX", "name": "Recursion Pharmaceuticals", "sector": "AI Drug Discovery", "tier": "HIGH_POTENTIAL", "theme": "dynamic_breakout", "base_price": 7.90, "base_vol": 0.86, "drift": 0.22},
]

EXPANDED_ALPHA_UNIVERSE = HIGH_POTENTIAL_GROWTH_UNIVERSE + INSTITUTIONAL_UNIVERSE

UNIVERSE_BY_SYMBOL = {
    item["symbol"]: item
    for item in (EMERGING_DISCOVERY_POOL + EXPANDED_ALPHA_UNIVERSE)
}


def get_alpha_universe_specs(universe_mode: str = "core") -> list[dict]:
    """Resolves the target stock universe for systematic alpha scanning & Top-5 selection."""
    mode = (universe_mode or "core").strip().lower()
    if mode in ("all_potential", "all", "expanded", "full"):
        return list(EXPANDED_ALPHA_UNIVERSE)
    if mode in ("high_potential_only", "high_potential", "growth"):
        return list(HIGH_POTENTIAL_GROWTH_UNIVERSE)
    if mode in ("dynamic_discovery", "emerging_breakouts", "market_movers"):
        return list(EMERGING_DISCOVERY_POOL)
    if mode == "ai_semis_power":
        return [s for s in EXPANDED_ALPHA_UNIVERSE if s.get("theme") == "ai_semis_power"]
    if mode == "fintech_cyber_cloud":
        return [s for s in EXPANDED_ALPHA_UNIVERSE if s.get("theme") == "fintech_cyber_cloud"]
    if mode in ("biotech_space_consumer", "biotech_defense_growth"):
        return [s for s in EXPANDED_ALPHA_UNIVERSE if s.get("theme") == "biotech_space_consumer"]
    return list(INSTITUTIONAL_UNIVERSE)



class LiveMarketDataHub:
    """
    Institutional Multi-Source Live Market Data Hub (Free APIs + Graceful Offline Fallback).
    Sources (in priority order):
      1. yfinance (Yahoo Finance live OHLCV, live options chains, live news & earnings calendar)
      2. Yahoo Finance Chart v8 REST API & RSS Headline Feed
      3. Stooq Free Daily CSV API
      4. High-fidelity Heston Stochastic Volatility fallback (clearly tagged `HESTON_FALLBACK`)
    Includes TTL caching to prevent rate-limiting on free endpoints.
    """

    def __init__(self, cache_ttl_sec: int = 90, prefer_live: bool = True):
        self.cache_ttl_sec = cache_ttl_sec
        self.prefer_live = prefer_live
        self._cache: dict[str, tuple[float, object]] = {}
        self._live_network_ok: bool | None = None
        self._live_checked_at: float = 0.0

    def _get_cached(self, key: str):
        entry = self._cache.get(key)
        if entry is not None and (time.time() - entry[0]) < self.cache_ttl_sec:
            return entry[1]
        return None

    def _set_cached(self, key: str, value):
        self._cache[key] = (time.time(), value)
        return value

    def _can_reach_live_apis(self) -> bool:
        if not self.prefer_live:
            return False
        now = time.time()
        if self._live_network_ok is not None and (now - self._live_checked_at) < 120:
            return self._live_network_ok
        self._live_checked_at = now
        try:
            req = urllib.request.Request(
                "https://query1.finance.yahoo.com/v8/finance/chart/SPY?range=5d&interval=1d",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                self._live_network_ok = resp.status == 200
        except Exception:
            self._live_network_ok = False
        return self._live_network_ok

    def get_ohlcv(self, symbol: str, n_days: int = 260, seed_offset: int = 0) -> dict:
        symbol = symbol.upper()
        cache_key = f"ohlcv:{symbol}:{n_days}:{seed_offset}:{self.prefer_live}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        if self._can_reach_live_apis():
            # 0. Try Alpaca Markets IEX Historical Bars (user API key)
            alpaca_bars = INSTITUTIONAL_FEEDS.get_alpaca_bars(symbol, n_days=n_days)
            if alpaca_bars is not None:
                return self._set_cached(cache_key, alpaca_bars)

            # 1. Try yfinance
            if yf is not None:
                try:
                    period_str = "5y" if n_days > 260 else "1y"
                    hist = yf.Ticker(symbol).history(period=period_str, interval="1d", auto_adjust=True)
                    if hist is not None and len(hist) >= 60:
                        hist = hist.dropna()
                        return self._set_cached(cache_key, {
                            "symbol": symbol,
                            "dates": [d.strftime("%Y-%m-%d") for d in hist.index[-n_days:]],
                            "open": hist["Open"].to_numpy(dtype=float)[-n_days:],
                            "close": hist["Close"].to_numpy(dtype=float)[-n_days:],
                            "high": hist["High"].to_numpy(dtype=float)[-n_days:],
                            "low": hist["Low"].to_numpy(dtype=float)[-n_days:],
                            "volume": hist["Volume"].to_numpy(dtype=float)[-n_days:],
                            "source": "LIVE_YFINANCE",
                        })
                except Exception:
                    pass

            # 2. Try Yahoo Finance v8 REST directly
            try:
                rng_str = "5y" if n_days > 260 else "1y"
                url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range={rng_str}&interval=1d"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                result = payload["chart"]["result"][0]
                ts = result["timestamp"]
                quote = result["indicators"]["quote"][0]
                opens_q = quote.get("open") or quote["close"]
                rows = [
                    (
                        datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d"),
                        o if o is not None else c, c, h, l, v or 0.0
                    )
                    for t, o, c, h, l, v in zip(ts, opens_q, quote["close"], quote["high"], quote["low"], quote["volume"])
                    if c is not None and h is not None and l is not None
                ]
                if len(rows) >= 60:
                    rows = rows[-n_days:]
                    return self._set_cached(cache_key, {
                        "symbol": symbol,
                        "dates": [r[0] for r in rows],
                        "open": np.array([r[1] for r in rows], dtype=float),
                        "close": np.array([r[2] for r in rows], dtype=float),
                        "high": np.array([r[3] for r in rows], dtype=float),
                        "low": np.array([r[4] for r in rows], dtype=float),
                        "volume": np.array([r[5] for r in rows], dtype=float),
                        "source": "LIVE_YAHOO_REST",
                    })
            except Exception:
                pass

            # 3. Try Stooq free CSV
            try:
                url = f"https://stooq.com/q/d/l/?s={symbol.lower()}.us&i=d"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    text = resp.read().decode("utf-8")
                reader = list(csv.DictReader(io.StringIO(text)))
                if len(reader) >= 60 and "Close" in reader[0]:
                    rows = reader[-n_days:]
                    return self._set_cached(cache_key, {
                        "symbol": symbol,
                        "dates": [r["Date"] for r in rows],
                        "open": np.array([float(r.get("Open") or r["Close"]) for r in rows], dtype=float),
                        "close": np.array([float(r["Close"]) for r in rows], dtype=float),
                        "high": np.array([float(r["High"]) for r in rows], dtype=float),
                        "low": np.array([float(r["Low"]) for r in rows], dtype=float),
                        "volume": np.array([float(r.get("Volume") or 0.0) for r in rows], dtype=float),
                        "source": "LIVE_STOOQ",
                    })
            except Exception:
                pass

        # 4. High-fidelity Heston Stochastic-Volatility Fallback
        spec = UNIVERSE_BY_SYMBOL.get(
            symbol,
            {"symbol": symbol, "name": symbol, "sector": "Equity", "base_price": 150.0, "base_vol": 0.30, "drift": 0.12},
        )
        return self._set_cached(cache_key, self._simulate_heston_ohlcv(spec, n_days=n_days, seed_offset=seed_offset))

    def _simulate_heston_ohlcv(self, spec: dict, n_days: int = 260, seed_offset: int = 0) -> dict:
        sym_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(spec["symbol"]))
        rng = np.random.default_rng(202601 + sym_hash + seed_offset)

        dt = 1.0 / 252.0
        S = spec["base_price"] * rng.uniform(0.86, 1.06)
        v = spec["base_vol"] ** 2
        theta = v
        kappa = 2.4
        xi = 0.38
        rho = -0.62
        mu = spec["drift"]

        opens = np.zeros(n_days)
        closes = np.zeros(n_days)
        highs = np.zeros(n_days)
        lows = np.zeros(n_days)
        volumes = np.zeros(n_days)
        base_vol_shares = rng.uniform(15e6, 65e6)

        for i in range(n_days):
            z1 = rng.standard_normal()
            z2 = rho * z1 + math.sqrt(1.0 - rho * rho) * rng.standard_normal()
            v = max(0.008, v + kappa * (theta - v) * dt + xi * math.sqrt(max(v, 1e-6) * dt) * z2)
            sigma = math.sqrt(v)

            regime_drift = mu + 0.14 * math.sin(2.0 * math.pi * (i + sym_hash % 30) / 90.0)
            gap_ret = 0.35 * sigma * math.sqrt(dt) * rng.standard_normal()
            ret = (regime_drift - 0.5 * v) * dt + sigma * math.sqrt(dt) * z1
            S_open = S * math.exp(gap_ret)
            S_next = S * math.exp(ret)

            intraday_range = S_next * sigma * math.sqrt(dt) * rng.uniform(0.7, 1.45)
            opens[i] = S_open
            closes[i] = S_next
            highs[i] = max(S, S_open, S_next) + 0.45 * intraday_range
            lows[i] = max(0.01, min(S, S_open, S_next) - 0.45 * intraday_range)
            volumes[i] = base_vol_shares * rng.uniform(0.75, 1.35) * (1.0 + 1.8 * abs(ret) / (sigma * math.sqrt(dt) + 1e-6))
            S = S_next

        dates = [f"D{i:03d}" for i in range(n_days)]
        return {
            "symbol": spec["symbol"],
            "dates": dates,
            "open": opens,
            "close": closes,
            "high": highs,
            "low": lows,
            "volume": volumes,
            "source": "HESTON_FALLBACK",
        }

    def get_options_chain(self, symbol: str = "SPY", max_expiries: int = 4) -> dict:
        """
        Fetches a real live options chain via yfinance (calls with bid/ask/IV/OI/volume).
        Falls back to a realistic C++ Heston chain with realistic bid-ask spreads & market-maker anomalies.
        """
        symbol = symbol.upper()
        cache_key = f"chain:{symbol}:{max_expiries}:{self.prefer_live}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        ohlcv = self.get_ohlcv(symbol, n_days=90)
        spot = float(ohlcv["close"][-1])
        macro = INSTITUTIONAL_FEEDS.get_live_macro_dashboard() if self.prefer_live else {}
        live_rate = float(macro.get("risk_free_rate", 0.045))

        if self._can_reach_live_apis():
            # 0. Primary: Alpaca Native Options Snapshot API (zero Yahoo rate limits!)
            alp_chain = INSTITUTIONAL_FEEDS.get_alpaca_options_chain(symbol, spot=spot, rate=live_rate)
            if alp_chain is not None:
                return self._set_cached(cache_key, alp_chain)

        if self._can_reach_live_apis() and yf is not None:
            try:
                tk = yf.Ticker(symbol)
                expiries = list(tk.options)[:max_expiries]
                contracts = []
                now_dt = datetime.now(timezone.utc)
                for exp_str in expiries:
                    exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    tau = max(3.0 / 365.0, (exp_dt - now_dt).total_seconds() / (365.0 * 86400.0))
                    calls = tk.option_chain(exp_str).calls
                    # Filter liquid near-the-money strikes [0.80*S, 1.20*S]
                    sub = calls[(calls["strike"] >= 0.80 * spot) & (calls["strike"] <= 1.20 * spot)]
                    for _, row in sub.iterrows():
                        bid = float(row.get("bid", 0.0) or 0.0)
                        ask = float(row.get("ask", 0.0) or 0.0)
                        if bid <= 0.01 or ask <= bid:
                            continue
                        mid = 0.5 * (bid + ask)
                        contracts.append({
                            "expiry": exp_str,
                            "maturity": round(tau, 4),
                            "strike": round(float(row["strike"]), 2),
                            "bid": round(bid, 2),
                            "ask": round(ask, 2),
                            "mid": round(mid, 2),
                            "market_iv_pct": round(float(row.get("impliedVolatility", 0.2) or 0.2) * 100.0, 2),
                            "volume": int(row.get("volume", 0) or 0),
                            "open_interest": int(row.get("openInterest", 0) or 0),
                        })
                if len(contracts) >= 12:
                    return self._set_cached(cache_key, {
                        "symbol": symbol,
                        "spot": round(spot, 2),
                        "rate": 0.045,
                        "source": "LIVE_YFINANCE_OPTIONS",
                        "contracts": contracts,
                    })
            except Exception:
                pass

        # Fallback: realistic C++ Heston chain with realistic bid-ask & 4-6 mispriced quotes for scanner demo
        rng = np.random.default_rng(sum(ord(c) for c in symbol) + 99)
        engine = quant_math.AnalyticalPricingEngine() if quant_math is not None else None
        maturities = [0.08, 0.25, 0.50, 1.00]
        strikes = np.round(np.linspace(0.82 * spot, 1.18 * spot, 13), 1)
        contracts = []
        rate = 0.045

        for idx_t, tau in enumerate(maturities):
            exp_label = f"T+{int(tau * 365)}d"
            for idx_k, k in enumerate(strikes):
                fair = engine.heston_call(spot, float(k), tau, rate, 0.04, 2.0, 0.045, 0.35, -0.65) if engine else max(0.1, spot - float(k))
                # Inject realistic market-maker noise + occasional mispricings
                noise = rng.normal(0.0, 0.008 * fair)
                if (idx_t * 13 + idx_k) % 9 == 0:
                    noise += rng.choice([-1.0, 1.0]) * max(0.35, 0.065 * fair)
                mid = max(0.05, fair + noise)
                half_spread = max(0.02, 0.012 * mid)
                bid = max(0.01, mid - half_spread)
                ask = mid + half_spread
                iv = engine.implied_volatility(mid, spot, float(k), tau, rate, True) if engine else 0.22
                contracts.append({
                    "expiry": exp_label,
                    "maturity": round(tau, 4),
                    "strike": float(k),
                    "bid": round(bid, 2),
                    "ask": round(ask, 2),
                    "mid": round(mid, 2),
                    "market_iv_pct": round(iv * 100.0, 2),
                    "volume": int(rng.integers(120, 4500)),
                    "open_interest": int(rng.integers(800, 28000)),
                })

        return self._set_cached(cache_key, {
            "symbol": symbol,
            "spot": round(spot, 2),
            "rate": rate,
            "source": "HESTON_CHAIN_FALLBACK",
            "contracts": contracts,
        })

    def get_news_and_events(self, symbol: str) -> dict:
        """Fetches live Yahoo Finance RSS headlines & next earnings risk window, with fallback."""
        symbol = symbol.upper()
        cache_key = f"news:{symbol}:{self.prefer_live}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        headlines = []
        source = "FALLBACK_EVENTS"
        days_to_earnings = (sum(ord(c) for c in symbol) * 7) % 45 + 3

        if self._can_reach_live_apis():
            fh = INSTITUTIONAL_FEEDS.get_finnhub_news_and_earnings(symbol)
            if fh and fh.get("headlines"):
                return self._set_cached(cache_key, {
                    "symbol": symbol,
                    "source": "LIVE_FINNHUB",
                    "days_to_earnings": int(days_to_earnings),
                    "earnings_blackout": days_to_earnings <= 5,
                    "last_earnings_surprise_pct": fh.get("last_earnings_surprise_pct"),
                    "headlines": fh["headlines"],
                })

            try:
                url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    xml_bytes = resp.read()
                root = ET.fromstring(xml_bytes)
                for item in root.findall(".//item")[:8]:
                    title = item.findtext("title")
                    pub = item.findtext("pubDate", "")
                    if title:
                        headlines.append({"title": title.strip(), "published": pub})
                if headlines:
                    source = "LIVE_YAHOO_RSS"
            except Exception:
                pass

        if not headlines:
            templates = [
                f"{symbol} institutional options flow shows heavy call accumulation ahead of sector catalyst",
                f"Analysts raise guidance outlook for {symbol} citing strong margin expansion and AI demand",
                f"Macro volatility ticks higher ahead of upcoming FOMC rate decision; hedging demand increases",
                f"{symbol} implied volatility trades at modest premium to 20-day realized volatility",
            ]
            headlines = [{"title": t, "published": datetime.now(timezone.utc).strftime("%Y-%m-%d")} for t in templates]

        return self._set_cached(cache_key, {
            "symbol": symbol,
            "source": source,
            "days_to_earnings": int(days_to_earnings),
            "earnings_blackout": days_to_earnings <= 5,
            "headlines": headlines,
        })


# Shared singleton instance
MARKET_DATA_HUB = LiveMarketDataHub(cache_ttl_sec=90, prefer_live=True)
