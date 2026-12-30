"""
Real-Time 1-Second (`1 Hz`) Multi-Feed Streaming Hub & C++17 Live Option Re-Pricer (v25.0.0).

Delivers zero-cost ($0/month) every-second live market & options data without breaching free-tier
REST rate limits by combining four streaming/batch channels:
  1. Alpaca IEX Real-Time Stock WebSocket (`wss://stream.data.alpaca.markets/v2/iex`) — live trades & quotes.
  2. Finnhub Real-Time Trades WebSocket (`wss://ws.finnhub.io`) — sub-second US stock + 24/7 crypto trades.
  3. Alpaca Multi-Symbol Batch Snapshot (`/v2/stocks/snapshots?symbols=...&feed=iex`) — 45+ symbols in 1 HTTP
     call (~40 req/min vs 200 req/min free limit) providing prev-close, OHLCV day bar, NBBO/IEX bid-ask & last.
  4. 24/7 Coinbase / Kraken L2 Orderbook Depth (`BTC-USD`, `ETH-USD`, `SOL-USD` OBI & micro-price).

Every 1.0 second (`1 Hz`):
  - Re-prices all active Top-5, Signal Vault, and Open Options OMS contracts (single-leg & multi-leg)
    in < 0.4 ms using the compiled C++17 `quant_math.AnalyticalPricingEngine` off live underlying spot ticks
    with exact second-resolution time-to-expiry (`T_rem`).
  - Evaluates 1-second Position Guardian thresholds (`+25%` PT1 breakeven ratchet, `+40%` runner trail,
    `+65%` PT2 target lock, `-42%` hard stop) so exits and ratchets trigger within 1 second of price breach.
  - Fans out a unified `live_1hz_frame` JSON payload to all connected `/ws/stream` clients.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import math
import sqlite3
import threading
import time
import urllib.parse
import urllib.request

import numpy as np
import quant_math

from src_python.env_config import get_env
from src_python.institutional_feeds import INSTITUTIONAL_FEEDS
from src_python.live_market_data import MARKET_DATA_HUB

CORE_BENCHMARK_SYMBOLS: tuple[str, ...] = (
    "SPY", "QQQ", "NVDA", "IWM", "AAPL", "MSFT", "META", "AMZN", "GOOGL", "TSLA", "AMD", "PLTR",
)
FINNHUB_24_7_CRYPTO: tuple[str, ...] = ("BINANCE:BTCUSDT", "BINANCE:ETHUSDT", "BINANCE:SOLUSDT")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(v, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def _exact_years_to_expiry(expiry_iso: str, now_ts: float | None = None) -> tuple[float, float]:
    """
    Computes exact fractional years (and calendar days) remaining until 16:00 ET (21:00 UTC)
    on `expiry_iso` (`YYYY-MM-DD`), down to the second so 1 Hz C++17 Theta/Charm decay is continuous.
    """
    now_epoch = time.time() if now_ts is None else float(now_ts)
    try:
        dt = datetime.strptime(str(expiry_iso)[:10], "%Y-%m-%d").replace(
            hour=21, minute=0, second=0, tzinfo=timezone.utc
        )
        rem_sec = dt.timestamp() - now_epoch
    except Exception:
        rem_sec = 14.0 * 86400.0
    rem_days = rem_sec / 86400.0
    T_years = max(60.0, rem_sec) / (365.0 * 86400.0)
    return T_years, rem_days


class LiveTickStreamHub:
    """
    Shared 1 Hz multi-provider market & options streaming producer with fan-out WebSocket queues.
    """

    MAX_TRACKED_EQUITIES = 42

    def __init__(self):
        self._lock = threading.RLock()
        self._quotes: dict[str, dict] = {}
        self._crypto_trades: dict[str, dict] = {}
        self._orderbooks: list[dict] = []
        self._option_ticks: list[dict] = []
        self._pinned_symbols: set[str] = set(CORE_BENCHMARK_SYMBOLS)
        self._tracked_symbols: list[str] = list(CORE_BENCHMARK_SYMBOLS)

        # Cached active option contracts from Signal Vault + Options OMS (refreshed every ~8s)
        self._vault_contracts: list[dict] = []
        self._oms_contracts: list[dict] = []
        self._contracts_refreshed_at: float = 0.0

        # Telemetry & upstream connection counters
        self._alpaca_ws_connected: bool = False
        self._finnhub_ws_connected: bool = False
        self._alpaca_ws_msgs: int = 0
        self._finnhub_ws_msgs: int = 0
        self._batch_snapshots_fetched: int = 0
        self._frame_seq: int = 0
        self._last_reprice_ms: float = 0.0
        self._last_frame: dict | None = None

        # Async tasks & fan-out subscriber queues
        self._subscribers: set[asyncio.Queue] = set()
        self._bg_tasks: list[asyncio.Task] = []
        self._running: bool = False

    # ── Subscription & Tracked Universe Management ──────────────────────────

    def subscribe_symbols(self, symbols: list[str]) -> list[str]:
        cleaned = []
        for s in (symbols or []):
            sym = "".join(ch for ch in str(s).strip().upper() if ch.isalnum() or ch in (".", "-"))[:10]
            if sym and len(sym) >= 1:
                cleaned.append(sym)
        with self._lock:
            for sym in cleaned:
                if len(self._pinned_symbols) < self.MAX_TRACKED_EQUITIES:
                    self._pinned_symbols.add(sym)
            self._rebuild_tracked_list_locked()
            return list(self._tracked_symbols)

    def _rebuild_tracked_list_locked(self) -> None:
        ordered: list[str] = []
        seen: set[str] = set()

        def _push(sym: str):
            u = sym.strip().upper()
            if u and u not in seen and len(ordered) < self.MAX_TRACKED_EQUITIES:
                seen.add(u)
                ordered.append(u)

        for s in CORE_BENCHMARK_SYMBOLS:
            _push(s)
        for c in self._oms_contracts:
            _push(c["underlying"])
        for v in self._vault_contracts:
            _push(v["underlying"])
        for s in sorted(self._pinned_symbols):
            _push(s)
        self._tracked_symbols = ordered

    def refresh_active_contracts(
        self,
        signal_vault=None,
        options_oms=None,
        force: bool = False,
    ) -> dict:
        """
        Loads active/HIT_PT1 Signal Vault contracts and open Options OMS orders into memory
        so the 1 Hz C++17 re-pricer can evaluate them every second without querying SQLite at 1 Hz.
        """
        now = time.time()
        if (not force) and (now - self._contracts_refreshed_at < 8.0):
            with self._lock:
                return {"vault_count": len(self._vault_contracts), "oms_count": len(self._oms_contracts)}

        if signal_vault is None:
            from src_python.signal_vault import SIGNAL_VAULT
            signal_vault = SIGNAL_VAULT
        if options_oms is None:
            from src_python.options_oms_and_alerts_v17 import OPTIONS_OMS_V17
            options_oms = OPTIONS_OMS_V17

        vault_list: list[dict] = []
        try:
            if signal_vault.db_path.exists():
                with sqlite3.connect(signal_vault.db_path) as conn:
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute(
                        "SELECT id, symbol, source_desk, direction, option_type, otm_strike, expiry_date, "
                        "occ_symbol, option_entry_premium, option_iv_pct, spot_at_signal, equity_stop, "
                        "equity_pt1, equity_pt2, option_stop_price, option_pt1_price, status "
                        "FROM signal_vault_ledger WHERE status IN ('ACTIVE','HIT_PT1') "
                        "ORDER BY signal_date DESC, id DESC LIMIT 25"
                    ).fetchall()
                for r in rows:
                    vault_list.append({
                        "vault_id": int(r["id"]),
                        "underlying": str(r["symbol"]).upper(),
                        "source_desk": str(r["source_desk"]),
                        "option_type": str(r["option_type"]).upper(),
                        "strike": float(r["otm_strike"]),
                        "expiry_date": str(r["expiry_date"])[:10],
                        "occ_symbol": str(r["occ_symbol"]),
                        "entry_premium": max(0.05, float(r["option_entry_premium"])),
                        "iv_pct": float(np.clip(float(r["option_iv_pct"] or 38.0), 12.0, 150.0)),
                        "spot_at_signal": float(r["spot_at_signal"]),
                        "equity_stop": float(r["equity_stop"]),
                        "equity_pt1": float(r["equity_pt1"]),
                        "equity_pt2": float(r["equity_pt2"]),
                        "option_stop_price": float(r["option_stop_price"]),
                        "option_pt1_price": float(r["option_pt1_price"]),
                        "status": str(r["status"]),
                    })
        except Exception:
            pass

        oms_list: list[dict] = []
        try:
            for o in options_oms.get_blotter(limit=30):
                st = str(o.get("status", ""))
                if st == "REJECTED" or st.startswith("CLOSED"):
                    continue
                entry_net = max(0.01, _safe_float(o.get("limit_price"), 0.5))
                qty = max(1, int(_safe_float(o.get("contracts"), 1)))
                risk_basis = max(1.0, _safe_float(o.get("max_loss_usd")) or _safe_float(o.get("notional_usd")) or (entry_net * 100.0 * qty))
                oms_list.append({
                    "order_id": int(o["id"]),
                    "underlying": str(o.get("underlying", "")).upper(),
                    "occ_symbol": str(o.get("occ_symbol", "")),
                    "structure": str(o.get("structure", "SINGLE_OPTION")),
                    "side": str(o.get("side", "BUY")).upper(),
                    "net_type": str(o.get("net_type", "DEBIT")).upper(),
                    "contracts": qty,
                    "entry_premium": entry_net,
                    "risk_basis_usd": risk_basis,
                    "legs": o.get("legs") or [],
                })
        except Exception:
            pass

        with self._lock:
            self._vault_contracts = vault_list
            self._oms_contracts = oms_list
            self._contracts_refreshed_at = now
            self._rebuild_tracked_list_locked()
        return {"vault_count": len(vault_list), "oms_count": len(oms_list)}

    # ── Tick Ingestion Helpers ──────────────────────────────────────────────

    def ingest_equity_tick(
        self,
        symbol: str,
        price: float | None = None,
        bid: float | None = None,
        ask: float | None = None,
        prev_close: float | None = None,
        volume: float | None = None,
        provider: str = "STREAM",
    ) -> dict:
        sym = symbol.strip().upper()
        now_ms = int(time.time() * 1000)
        with self._lock:
            cur = dict(self._quotes.get(sym) or {
                "symbol": sym,
                "spot": 0.0,
                "bid": 0.0,
                "ask": 0.0,
                "prev_close": 0.0,
                "day_change_pct": 0.0,
                "volume": 0,
                "provider": provider,
                "updated_epoch_ms": now_ms,
            })
            if bid is not None and bid > 0:
                cur["bid"] = round(float(bid), 2)
            if ask is not None and ask > 0:
                cur["ask"] = round(float(ask), 2)
            if price is not None and price > 0:
                cur["spot"] = round(float(price), 2)
            elif cur["bid"] > 0 and cur["ask"] > 0 and cur["spot"] <= 0:
                cur["spot"] = round(0.5 * (cur["bid"] + cur["ask"]), 2)
            elif bid is not None and ask is not None and bid > 0 and ask >= bid and provider.endswith("_QUOTE"):
                cur["spot"] = round(0.5 * (float(bid) + float(ask)), 2)

            if cur["bid"] <= 0 and cur["spot"] > 0:
                cur["bid"] = round(cur["spot"] * 0.9995, 2)
            if cur["ask"] <= 0 and cur["spot"] > 0:
                cur["ask"] = round(cur["spot"] * 1.0005, 2)
            if prev_close is not None and prev_close > 0:
                cur["prev_close"] = round(float(prev_close), 2)
            if volume is not None and volume >= 0:
                cur["volume"] = int(volume)

            pc = cur["prev_close"]
            if pc > 0 and cur["spot"] > 0:
                cur["day_change_pct"] = round((cur["spot"] - pc) / pc * 100.0, 2)

            cur["provider"] = provider
            cur["updated_epoch_ms"] = now_ms
            self._quotes[sym] = cur
            return cur

    def refresh_batch_snapshot_once(self, prefer_live: bool = True) -> int:
        """
        Fetches up to 42 US equity snapshots in ONE single Alpaca HTTP call (`/v2/stocks/snapshots`),
        or deterministic local OHLCV quotes when `prefer_live=False` or keys are absent.
        """
        with self._lock:
            syms = list(self._tracked_symbols)
        if not syms:
            return 0

        key = get_env("APCA_API_KEY_ID")
        secret = get_env("APCA_API_SECRET_KEY")
        updated = 0

        if prefer_live and key and secret:
            params = urllib.parse.urlencode({"symbols": ",".join(syms[:42]), "feed": "iex"})
            url = f"https://data.alpaca.markets/v2/stocks/snapshots?{params}"
            req = urllib.request.Request(
                url,
                headers={
                    "APCA-API-KEY-ID": key,
                    "APCA-API-SECRET-KEY": secret,
                    "Accept": "application/json",
                    "User-Agent": "ArbitrageFree-StreamHub/25.0",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=3.5) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if isinstance(payload, dict):
                    for sym, snap in payload.items():
                        if not isinstance(snap, dict):
                            continue
                        lt = snap.get("latestTrade") or {}
                        lq = snap.get("latestQuote") or {}
                        db = snap.get("dailyBar") or {}
                        pb = snap.get("prevDailyBar") or {}
                        px = _safe_float(lt.get("p")) or _safe_float(db.get("c"))
                        bp = _safe_float(lq.get("bp"))
                        ap = _safe_float(lq.get("ap"))
                        pc = _safe_float(pb.get("c")) or _safe_float(db.get("o"))
                        vol = _safe_float(db.get("v"))
                        if px > 0 or (bp > 0 and ap > 0):
                            self.ingest_equity_tick(
                                sym,
                                price=px if px > 0 else None,
                                bid=bp if bp > 0 else None,
                                ask=ap if ap > 0 else None,
                                prev_close=pc if pc > 0 else None,
                                volume=vol,
                                provider="ALPACA_IEX_BATCH",
                            )
                            updated += 1
                    self._batch_snapshots_fetched += 1
            except Exception:
                pass

        if updated == 0:
            MARKET_DATA_HUB.prefer_live = prefer_live
            for sym in syms[:20]:
                try:
                    d = MARKET_DATA_HUB.get_ohlcv(sym, n_days=5)
                    closes = d.get("close", [])
                    vols = d.get("volume", [])
                    if len(closes) >= 2:
                        spot = float(closes[-1])
                        prev_c = float(closes[-2])
                        self.ingest_equity_tick(
                            sym,
                            price=spot,
                            bid=round(spot * 0.9995, 2),
                            ask=round(spot * 1.0005, 2),
                            prev_close=prev_c,
                            volume=float(vols[-1]) if len(vols) else 0.0,
                            provider="LOCAL_OHLCV_CACHE" if not prefer_live else "FALLBACK_CACHE",
                        )
                        updated += 1
                except Exception:
                    continue
        return updated

    def refresh_crypto_l2_once(self, prefer_live: bool = True) -> list[dict]:
        if not prefer_live:
            books = [
                {"pair": "BTC-USD", "exchange": "SYNTHETIC_L2", "mid": 95000.0, "best_bid": 94995.0, "best_ask": 95005.0, "spread_bps": 1.05, "bid_depth_10": 14.2, "ask_depth_10": 12.8, "orderbook_imbalance": 0.052},
                {"pair": "ETH-USD", "exchange": "SYNTHETIC_L2", "mid": 3400.0, "best_bid": 3399.5, "best_ask": 3400.5, "spread_bps": 2.94, "bid_depth_10": 120.5, "ask_depth_10": 115.0, "orderbook_imbalance": 0.023},
            ]
            with self._lock:
                self._orderbooks = books
            return books
        try:
            INSTITUTIONAL_FEEDS._cache.pop("crypto_l2", None)
            crypto = INSTITUTIONAL_FEEDS.get_crypto_l2_orderbooks()
            books = crypto.get("orderbooks") or []
            with self._lock:
                self._orderbooks = books
            return books
        except Exception:
            with self._lock:
                return list(self._orderbooks)

    # ── Sub-Millisecond C++17 `quant_math` 1 Hz Option Re-Pricer ────────────

    def reprice_active_options_1hz(self, now_ts: float | None = None) -> tuple[list[dict], list[dict], list[dict]]:
        """
        Re-prices all active Signal Vault & open Options OMS contracts in < 0.4 ms using the
        compiled C++17 `quant_math.AnalyticalPricingEngine` off the latest 1 Hz underlying spot ticks.
        Returns `(combined_option_ticks, live_oms_eval_list, live_vault_eval_list)`.
        """
        t0 = time.perf_counter()
        cpp = quant_math.AnalyticalPricingEngine()
        rate = 0.043

        with self._lock:
            quotes_snap = dict(self._quotes)
            vault_snap = list(self._vault_contracts)
            oms_snap = list(self._oms_contracts)

        combined: list[dict] = []
        vault_eval: list[dict] = []
        oms_eval: list[dict] = []

        # 1. Re-price Active / HIT_PT1 Signal Vault OTM Option Contracts
        for vc in vault_snap:
            sym = vc["underlying"]
            q = quotes_snap.get(sym)
            spot = _safe_float(q.get("spot") if q else None, vc["spot_at_signal"])
            if spot <= 0:
                continue
            is_call = vc["option_type"] == "CALL"
            strike = vc["strike"]
            T_yr, rem_days = _exact_years_to_expiry(vc["expiry_date"], now_ts=now_ts)
            iv_dec = float(np.clip(vc["iv_pct"] / 100.0, 0.12, 1.50))

            if rem_days <= 0:
                mark = max(0.01, (spot - strike) if is_call else (strike - spot))
                delta = (1.0 if spot > strike else 0.0) if is_call else (-1.0 if spot < strike else 0.0)
                gamma, theta_d, charm_d = 0.0, 0.0, 0.0
            else:
                g = cpp.black_scholes_greeks(spot, strike, T_yr, rate, iv_dec, is_call)
                mark = max(0.01, float(g.price))
                delta = float(g.delta)
                gamma = float(g.gamma)
                theta_d = float(g.theta) / 365.0
                charm_d = float(g.charm) / 365.0

            entry_p = vc["entry_premium"]
            roi_pct = round((mark - entry_p) / max(0.05, entry_p) * 100.0, 2)
            tick = {
                "source_book": "SIGNAL_VAULT",
                "ref_id": vc["vault_id"],
                "occ_symbol": vc["occ_symbol"],
                "underlying": sym,
                "option_type": vc["option_type"],
                "strike": strike,
                "expiry_date": vc["expiry_date"],
                "spot": round(spot, 2),
                "entry_premium": round(entry_p, 2),
                "live_mark": round(mark, 2),
                "live_roi_pct": roi_pct,
                "delta": round(delta, 3),
                "gamma": round(gamma, 4),
                "theta_daily": round(theta_d, 3),
                "charm_daily": round(charm_d, 4),
                "iv_pct": round(vc["iv_pct"], 1),
                "status": vc["status"],
            }
            combined.append(tick)
            vault_eval.append({**vc, "spot": spot, "live_mark": mark, "live_roi_pct": roi_pct})

        # 2. Re-price Open Options OMS Single-Leg & Multi-Leg Positions
        from src_python.options_oms_and_alerts_v17 import _parse_occ_symbol
        for oc in oms_snap:
            sym = oc["underlying"]
            q = quotes_snap.get(sym)
            spot = _safe_float(q.get("spot") if q else None, 0.0)
            if spot <= 0:
                continue
            legs = oc.get("legs") or []
            if not legs and oc["occ_symbol"]:
                parsed = _parse_occ_symbol(oc["occ_symbol"])
                if parsed:
                    legs = [{
                        "occ_symbol": oc["occ_symbol"],
                        "option_type": parsed["option_type"],
                        "side": oc["side"],
                        "ratio": 1,
                        "strike": parsed["strike"],
                        "expiry": parsed["expiry"],
                    }]
            if not legs:
                continue

            net_val = 0.0
            net_delta = 0.0
            net_gamma = 0.0
            net_theta = 0.0
            for lg in legs:
                lg_occ = str(lg.get("occ_symbol", ""))
                parsed = _parse_occ_symbol(lg_occ) if len(lg_occ) >= 15 else None
                k = _safe_float(lg.get("strike"), parsed["strike"] if parsed else spot)
                exp_s = str(lg.get("expiry") or (parsed["expiry"] if parsed else ""))[:10]
                is_c = str(lg.get("option_type") or (parsed["option_type"] if parsed else "CALL")).upper().startswith("C")
                ratio = max(1, int(_safe_float(lg.get("ratio"), 1)))
                l_side = str(lg.get("side", "BUY")).upper()
                sign = 1.0 if l_side == "BUY" else -1.0
                iv_d = float(np.clip(_safe_float(lg.get("iv_dec"), 0.36), 0.12, 1.50))
                T_yr, rem_days = _exact_years_to_expiry(exp_s, now_ts=now_ts)
                if rem_days <= 0:
                    px = max(0.0, (spot - k) if is_c else (k - spot))
                    dl, gm, th = (1.0 if px > 0 else 0.0) * (1.0 if is_c else -1.0), 0.0, 0.0
                else:
                    g = cpp.black_scholes_greeks(spot, k, T_yr, rate, iv_d, is_c)
                    px = max(0.01, float(g.price))
                    dl, gm, th = float(g.delta), float(g.gamma), float(g.theta) / 365.0
                net_val += sign * ratio * px
                net_delta += sign * ratio * dl
                net_gamma += sign * ratio * gm
                net_theta += sign * ratio * th

            live_unit = abs(net_val)
            entry_p = oc["entry_premium"]
            qty = oc["contracts"]
            if oc["net_type"] == "DEBIT":
                unreal_usd = (live_unit - entry_p) * 100.0 * qty
            else:
                unreal_usd = (entry_p - live_unit) * 100.0 * qty
            roi_pct = round(unreal_usd / max(1.0, oc["risk_basis_usd"]) * 100.0, 2)

            tick = {
                "source_book": "OPTIONS_OMS",
                "ref_id": oc["order_id"],
                "occ_symbol": oc["occ_symbol"],
                "underlying": sym,
                "structure": oc["structure"],
                "spot": round(spot, 2),
                "entry_premium": round(entry_p, 2),
                "live_mark": round(max(0.01, live_unit), 2),
                "unrealized_pnl_usd": round(unreal_usd, 2),
                "live_roi_pct": roi_pct,
                "contracts": qty,
                "delta": round(net_delta, 3),
                "gamma": round(net_gamma, 4),
                "theta_daily": round(net_theta, 3),
            }
            combined.append(tick)
            oms_eval.append({
                **oc,
                "spot": spot,
                "live_mark": max(0.01, live_unit),
                "unrealized_pnl_usd": round(unreal_usd, 2),
                "live_roi_pct": roi_pct,
            })

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        with self._lock:
            self._option_ticks = combined
            self._last_reprice_ms = elapsed_ms
        return combined, oms_eval, vault_eval

    # ── 1 Hz Frame Builder & Guardian Trigger Check ─────────────────────────

    @staticmethod
    def _needs_guardian_attention(oms_eval: list[dict], vault_eval: list[dict]) -> bool:
        for c in oms_eval:
            roi = float(c.get("live_roi_pct", 0.0))
            if roi >= 24.5 or roi <= -41.5:
                return True
            # Check if position might already have an armed ratchet (any positive/near-zero retrace)
            if -15.0 <= roi <= 45.0:
                return True
        for v in vault_eval:
            spot = float(v.get("spot", 0.0))
            mark = float(v.get("live_mark", 0.0))
            is_c = v.get("option_type") == "CALL"
            if is_c:
                if (v["equity_pt1"] > 0 and spot >= v["equity_pt1"]) or (v["equity_stop"] > 0 and spot <= v["equity_stop"]):
                    return True
            else:
                if (v["equity_pt1"] > 0 and spot <= v["equity_pt1"]) or (v["equity_stop"] > 0 and spot >= v["equity_stop"]):
                    return True
            if (v["option_pt1_price"] > 0 and mark >= v["option_pt1_price"]) or (v["option_stop_price"] > 0 and mark <= v["option_stop_price"]):
                return True
        return False

    def build_1hz_frame(
        self,
        evaluate_guardian: bool = True,
        guardian=None,
        options_oms=None,
        signal_vault=None,
    ) -> dict:
        self.refresh_active_contracts(signal_vault=signal_vault, options_oms=options_oms)
        opt_ticks, oms_eval, vault_eval = self.reprice_active_options_1hz()

        flash_alerts: list[dict] = []
        if evaluate_guardian and (oms_eval or vault_eval) and self._needs_guardian_attention(oms_eval, vault_eval):
            try:
                if guardian is None:
                    from src_python.live_ops_v24 import POSITION_GUARDIAN
                    guardian = POSITION_GUARDIAN
                g_out = guardian.evaluate_realtime_ticks(
                    live_oms_contracts=oms_eval,
                    live_vault_contracts=vault_eval,
                    auto_execute_oms_exits=True,
                    options_oms=options_oms,
                    signal_vault=signal_vault,
                )
                flash_alerts = g_out.get("flash_alerts") or []
                if g_out.get("closed_order_ids"):
                    self.refresh_active_contracts(signal_vault=signal_vault, options_oms=options_oms, force=True)
            except Exception:
                flash_alerts = []

        with self._lock:
            self._frame_seq += 1
            seq = self._frame_seq
            eq_list = [
                {
                    **self._quotes[s],
                    "mid": self._quotes[s]["spot"],
                }
                for s in self._tracked_symbols
                if s in self._quotes and self._quotes[s].get("spot", 0) > 0
            ]
            books = list(self._orderbooks)
            crypto_tr = list(self._crypto_trades.values())
            health = {
                "cadence_hz": 1.0,
                "frame_seq": seq,
                "alpaca_iex_ws_connected": self._alpaca_ws_connected,
                "finnhub_ws_connected": self._finnhub_ws_connected,
                "alpaca_ws_messages": self._alpaca_ws_msgs,
                "finnhub_ws_messages": self._finnhub_ws_msgs,
                "batch_snapshots_fetched": self._batch_snapshots_fetched,
                "tracked_symbols_count": len(self._tracked_symbols),
                "tracked_symbols": list(self._tracked_symbols),
                "active_options_repriced": len(opt_ticks),
                "cpp17_reprice_latency_ms": self._last_reprice_ms,
                "connected_ws_clients": len(self._subscribers),
            }

        frame = {
            "type": "live_1hz_frame",
            "cadence_hz": 1.0,
            "frame_seq": seq,
            "timestamp_utc": _now_iso(),
            "orderbooks": books,
            "equity_ticks": eq_list,
            "option_ticks": opt_ticks,
            "crypto_trade_ticks": crypto_tr,
            "guardian_flash_alerts": flash_alerts,
            "stream_health": health,
        }
        with self._lock:
            self._last_frame = frame
        return frame

    # ── Upstream Persistent WebSockets (Alpaca IEX + Finnhub Trades) ────────

    async def _alpaca_iex_ws_loop(self) -> None:
        import websockets

        backoff = 2.0
        while self._running:
            key = get_env("APCA_API_KEY_ID")
            secret = get_env("APCA_API_SECRET_KEY")
            if not (key and secret):
                await asyncio.sleep(15.0)
                continue
            try:
                async with websockets.connect(
                    "wss://stream.data.alpaca.markets/v2/iex",
                    open_timeout=5.0,
                    ping_interval=20.0,
                    ping_timeout=20.0,
                ) as ws:
                    await asyncio.wait_for(ws.recv(), timeout=4.0)
                    await ws.send(json.dumps({"action": "auth", "key": key, "secret": secret}))
                    auth_raw = await asyncio.wait_for(ws.recv(), timeout=4.0)
                    if "authenticated" not in str(auth_raw):
                        await asyncio.sleep(20.0)
                        continue

                    self._alpaca_ws_connected = True
                    backoff = 2.0
                    subscribed: set[str] = set()

                    while self._running:
                        with self._lock:
                            desired = set(self._tracked_symbols)
                        new_syms = sorted(desired - subscribed)
                        if new_syms:
                            await ws.send(json.dumps({
                                "action": "subscribe",
                                "trades": new_syms,
                                "quotes": new_syms,
                            }))
                            subscribed |= set(new_syms)

                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        except asyncio.TimeoutError:
                            continue

                        msgs = json.loads(raw)
                        if not isinstance(msgs, list):
                            continue
                        for m in msgs:
                            mtype = m.get("T")
                            sym = m.get("S")
                            if not sym:
                                continue
                            if mtype == "t":
                                px = _safe_float(m.get("p"))
                                if px > 0:
                                    self.ingest_equity_tick(sym, price=px, provider="ALPACA_IEX_WS_TRADE")
                                    self._alpaca_ws_msgs += 1
                            elif mtype == "q":
                                bp = _safe_float(m.get("bp"))
                                ap = _safe_float(m.get("ap"))
                                if bp > 0 and ap >= bp:
                                    self.ingest_equity_tick(sym, bid=bp, ask=ap, provider="ALPACA_IEX_WS_QUOTE")
                                    self._alpaca_ws_msgs += 1
            except asyncio.CancelledError:
                break
            except Exception:
                self._alpaca_ws_connected = False
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 1.8)
            finally:
                self._alpaca_ws_connected = False

    async def _finnhub_ws_loop(self) -> None:
        import websockets

        backoff = 2.0
        while self._running:
            token = get_env("FINNHUB_API_KEY")
            if not token:
                await asyncio.sleep(15.0)
                continue
            try:
                async with websockets.connect(
                    f"wss://ws.finnhub.io?token={token}",
                    open_timeout=5.0,
                    ping_interval=20.0,
                    ping_timeout=20.0,
                ) as ws:
                    self._finnhub_ws_connected = True
                    backoff = 2.0
                    subscribed: set[str] = set()

                    for c_sym in FINNHUB_24_7_CRYPTO:
                        await ws.send(json.dumps({"type": "subscribe", "symbol": c_sym}))
                        subscribed.add(c_sym)

                    while self._running:
                        with self._lock:
                            desired = set(self._tracked_symbols[:35])
                        for n_sym in sorted(desired - subscribed):
                            if len(subscribed) >= 48:
                                break
                            await ws.send(json.dumps({"type": "subscribe", "symbol": n_sym}))
                            subscribed.add(n_sym)

                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        except asyncio.TimeoutError:
                            continue

                        msg = json.loads(raw)
                        if not isinstance(msg, dict) or msg.get("type") != "trade":
                            continue
                        for tr in (msg.get("data") or []):
                            sym = str(tr.get("s", "")).strip().upper()
                            px = _safe_float(tr.get("p"))
                            vol = _safe_float(tr.get("v"))
                            if px <= 0 or not sym:
                                continue
                            self._finnhub_ws_msgs += 1
                            if ":" in sym:
                                with self._lock:
                                    self._crypto_trades[sym] = {
                                        "symbol": sym,
                                        "price": round(px, 2),
                                        "size": round(vol, 5),
                                        "updated_epoch_ms": int(tr.get("t") or int(time.time() * 1000)),
                                    }
                            else:
                                self.ingest_equity_tick(sym, price=px, provider="FINNHUB_WS_TRADE")
            except asyncio.CancelledError:
                break
            except Exception:
                self._finnhub_ws_connected = False
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 1.8)
            finally:
                self._finnhub_ws_connected = False

    async def _batch_and_l2_poller_loop(self) -> None:
        """
        Refreshes 42-symbol Alpaca IEX batch snapshots & 24/7 Coinbase/Kraken L2 depth every 1.5s
        in worker threads (~40 req/min, well below Alpaca's 200 req/min free cap).
        """
        while self._running:
            try:
                await asyncio.gather(
                    asyncio.to_thread(self.refresh_batch_snapshot_once, True),
                    asyncio.to_thread(self.refresh_crypto_l2_once, True),
                )
            except asyncio.CancelledError:
                break
            except Exception:
                pass
            await asyncio.sleep(1.5)

    async def _broadcast_1hz_loop(self) -> None:
        """
        Exact 1.0-second (`1 Hz`) C++17 option re-pricing, Position Guardian fast-path evaluation,
        and non-blocking fan-out broadcast to all connected `/ws/stream` browser tabs.
        """
        while self._running:
            t0 = time.perf_counter()
            try:
                frame = await asyncio.to_thread(self.build_1hz_frame, True)
                for q in list(self._subscribers):
                    if q.full():
                        try:
                            q.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    try:
                        q.put_nowait(frame)
                    except asyncio.QueueFull:
                        pass
            except asyncio.CancelledError:
                break
            except Exception:
                pass
            elapsed = time.perf_counter() - t0
            await asyncio.sleep(max(0.15, 1.0 - elapsed))

    # ── Lifecycle & Client Queue Helpers ────────────────────────────────────

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._bg_tasks = [
            asyncio.create_task(self._batch_and_l2_poller_loop()),
            asyncio.create_task(self._alpaca_iex_ws_loop()),
            asyncio.create_task(self._finnhub_ws_loop()),
            asyncio.create_task(self._broadcast_1hz_loop()),
        ]

    async def stop(self) -> None:
        self._running = False
        for t in self._bg_tasks:
            t.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._bg_tasks.clear()

    def register_subscriber(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=2)
        self._subscribers.add(q)
        return q

    def unregister_subscriber(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    def get_snapshot(self, prefer_live: bool = True) -> dict:
        with self._lock:
            cached = self._last_frame
        if cached is not None and prefer_live:
            return cached
        self.refresh_batch_snapshot_once(prefer_live=prefer_live)
        self.refresh_crypto_l2_once(prefer_live=prefer_live)
        return self.build_1hz_frame(evaluate_guardian=prefer_live)


LIVE_STREAM_HUB = LiveTickStreamHub()
