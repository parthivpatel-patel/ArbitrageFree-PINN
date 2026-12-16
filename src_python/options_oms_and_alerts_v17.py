"""
v17.0 1-Click Alpaca Paper Options OMS & 3:30 PM ET T-1 Earnings Phone/Discord/Slack Alerter:
  1. Formats standard 21-char OCC option contract symbols (e.g. MU261218C00855000).
  2. Synchronously validates every option order through FIREWALL_V12 before routing to
     Alpaca Paper API (/v2/orders) or local SQLite paper blotter (data/options_oms.db).
  3. Generates & dispatches a mobile-ready 3:30 PM ET T-1 Earnings Play-Callout Briefing
     for tomorrow's top 10/10-factor earnings setups to Discord/Slack webhooks.
"""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import urllib.error
import urllib.request

from src_python.earnings_1dte_engine_v16 import (
    get_upcoming_earnings_calendar,
    predict_post_earnings_and_1dte_otm,
)
from src_python.env_config import get_env
from src_python.production_firewall_v12 import FIREWALL_V12


def build_occ_symbol(underlying: str, option_type: str, strike: float, days_ahead: int = 2) -> str:
    """Builds standard OCC option symbol: ROOT + YYMMDD + C/P + 8-digit strike (x1000)."""
    root = underlying.strip().upper()[:6]
    # Snap expiry to next Friday (or +days_ahead if already Friday)
    now = datetime.now(timezone.utc).date()
    exp = now + timedelta(days=max(1, days_ahead))
    while exp.weekday() != 4:  # Friday = 4
        exp += timedelta(days=1)
    cp = "C" if option_type.strip().upper().startswith("C") else "P"
    strike_int = int(round(float(strike) * 1000.0))
    return f"{root}{exp.strftime('%y%m%d')}{cp}{strike_int:08d}"


class OptionsPaperOMS:
    """Firewall-protected 1-Click Options Paper OMS with Alpaca Paper routing & SQLite blotter."""

    def __init__(self, db_path: str = "data/options_oms.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS option_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    underlying TEXT NOT NULL,
                    occ_symbol TEXT NOT NULL,
                    structure TEXT NOT NULL,
                    side TEXT NOT NULL,
                    contracts INTEGER NOT NULL,
                    limit_price REAL NOT NULL,
                    notional_usd REAL NOT NULL,
                    status TEXT NOT NULL,
                    venue TEXT NOT NULL,
                    risk_note TEXT NOT NULL
                )
                """
            )

    def _route_alpaca_option(self, occ_symbol: str, side: str, qty: int, limit_price: float) -> tuple[bool, str]:
        key = get_env("APCA_API_KEY_ID", "")
        secret = get_env("APCA_API_SECRET_KEY", "")
        if not key or not secret:
            return False, "ALPACA_KEYS_NOT_SET"
        payload = json.dumps({
            "symbol": occ_symbol,
            "qty": str(int(qty)),
            "side": side.lower(),
            "type": "limit",
            "limit_price": str(round(float(limit_price), 2)),
            "time_in_force": "day",
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://paper-api.alpaca.markets/v2/orders",
            data=payload,
            headers={
                "APCA-API-KEY-ID": key,
                "APCA-API-SECRET-KEY": secret,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return True, f"ALPACA_PAPER_ACCEPTED ({data.get('id', 'ok')[:8]})"
        except urllib.error.HTTPError as e:
            return False, f"ALPACA_FALLBACK_PAPER (HTTP {e.code})"
        except Exception as e:
            return False, f"ALPACA_FALLBACK_PAPER ({type(e).__name__})"

    def submit_options_order(
        self,
        underlying: str,
        option_type: str,
        strike: float,
        contracts: int,
        limit_price: float,
        structure: str = "1DTE_OTM_SINGLE",
        side: str = "BUY",
        route_to_alpaca: bool = False,
        nav: float = 1_000_000.0,
    ) -> dict:
        sym = underlying.strip().upper()
        occ = build_occ_symbol(sym, option_type, strike)
        notional = round(float(contracts) * float(limit_price) * 100.0, 2)
        ts = datetime.now(timezone.utc).isoformat()

        # Mandatory v12 Pre-Trade Firewall validation (notional, kill-switch, concentration, rate limit)
        fw = FIREWALL_V12.validate_order(
            symbol=sym,
            side=side,
            qty=int(contracts) * 100,
            limit_price=float(limit_price),
            ref_price=float(limit_price),
            nav=nav,
        )

        if fw["decision"] != "APPROVED":
            status = "REJECTED"
            venue = "FIREWALL_BLOCK"
            note = f"BLOCKED BY FIREWALL: {', '.join(fw['failed_rules'])}"
        else:
            status = "PAPER_FILLED"
            venue = "LOCAL_OPTIONS_PAPER"
            note = "PASSED ALL 5 FIREWALL RULES"
            if route_to_alpaca:
                ok, alp_msg = self._route_alpaca_option(occ, side, contracts, limit_price)
                if ok:
                    status = "ALPACA_ACCEPTED"
                    venue = "ALPACA_PAPER_OPTIONS"
                note = f"{note} · {alp_msg}"

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO option_orders
                (timestamp_utc, underlying, occ_symbol, structure, side, contracts, limit_price, notional_usd, status, venue, risk_note)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (ts, sym, occ, structure, side.upper(), int(contracts), round(float(limit_price), 2), notional, status, venue, note),
            )

        return {
            "timestamp_utc": ts,
            "underlying": sym,
            "occ_symbol": occ,
            "structure": structure,
            "side": side.upper(),
            "contracts": int(contracts),
            "limit_price": round(float(limit_price), 2),
            "notional_usd": notional,
            "status": status,
            "venue": venue,
            "risk_note": note,
        }

    def get_blotter(self, limit: int = 15) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM option_orders ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
            return [dict(r) for r in rows]


OPTIONS_OMS_V17 = OptionsPaperOMS()


def dispatch_t1_earnings_alert(webhook_url: str = "", prefer_live: bool = True, top_n: int = 3) -> dict:
    """
    3:30 PM ET Institutional T-1 Earnings Phone/Discord/Slack Alert Generator:
      - Scans tomorrow's T-1 earnings calendar.
      - Runs the full 10/10-factor Earnings Play-Caller on the top `top_n` T-1 tickers.
      - Formats a crisp mobile-friendly briefing and dispatches to webhook if provided or configured in env.
    """
    cal = get_upcoming_earnings_calendar(days_ahead=3, prefer_live=prefer_live)
    t1_syms = [e["symbol"] for e in cal["events"] if e.get("is_t_minus_1")][:top_n]
    if not t1_syms:
        t1_syms = [e["symbol"] for e in cal["events"]][:top_n]

    lines = [
        f"**ArbitrageFree-PINN v17.0 — 3:30 PM ET T-1 Earnings Play Callout ({cal['as_of_date']})**",
        f"Calendar: {cal['source']} · {cal['t_minus_1_count']} T-1 Releases Tomorrow",
        "",
    ]
    picks = []
    for sym in t1_syms:
        try:
            p = predict_post_earnings_and_1dte_otm(sym, capital=100_000.0, risk_pct=1.0, prefer_live=prefer_live)
            o = p["trade_1dte_otm"]
            sp = p["iv_crush_protected_spread"]
            picks.append({
                "symbol": sym,
                "play_callout": p["play_callout"],
                "target": p["predicted_post_earnings_price"],
                "prob_pct": p["calibrated_dir_prob_pct"],
            })
            lines.append(
                f"• **{sym}** (${p['spot']} → **${p['predicted_post_earnings_price']}**, Prob {p['calibrated_dir_prob_pct']}%)\n"
                f"  ↳ **CALLOUT:** `{p['play_callout']}`\n"
                f"  ↳ 1DTE OTM: ${o['strike']} {o['option_type']} @ ${o['entry_premium']} (BE ${o['breakeven_price']}) | "
                f"Spread: Debit ${sp['net_debit']} (R:R {sp['reward_risk_ratio']}x)"
            )
        except Exception:
            continue

    briefing_text = "\n".join(lines)
    target_url = (webhook_url or os.getenv("DISCORD_WEBHOOK_URL", "") or os.getenv("SLACK_WEBHOOK_URL", "")).strip()
    status = "PREVIEW_ONLY (Set webhook URL to push to phone/Discord/Slack)"

    if target_url.startswith("http"):
        try:
            payload = json.dumps({"content": briefing_text, "text": briefing_text}).encode("utf-8")
            req = urllib.request.Request(target_url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=6.0):
                status = "DISPATCHED_TO_WEBHOOK"
        except Exception as e:
            status = f"WEBHOOK_ERROR ({type(e).__name__})"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "t1_symbols": t1_syms,
        "picks": picks,
        "briefing_text": briefing_text,
    }
