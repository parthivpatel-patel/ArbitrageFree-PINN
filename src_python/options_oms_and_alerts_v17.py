"""
v17.0 → v20.0 1-Click & Multi-Leg Atomic Alpaca Paper Options OMS + Live MTM + 3:30 PM ET T-1 Alerter:
  1. Formats standard 21-char OCC option contract symbols (e.g. MU261218C00855000) with explicit or snapped expiry.
  2. Supports both single-leg 1DTE OTM tickets and atomic multi-leg structures (2-leg Debit/Credit Spreads,
     4-leg Iron Condors) with exact defined-risk max-loss validation through FIREWALL_V12.
  3. Marks open option & spread positions to market against live Alpaca option snapshots / C++17 Black-Scholes.
  4. Generates & dispatches mobile-ready 3:30 PM ET T-1 Earnings Play-Callout Briefings to Discord/Slack webhooks.
"""

from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import urllib.error
import urllib.request

import quant_math
from src_python.earnings_1dte_engine_v16 import (
    get_upcoming_earnings_calendar,
    predict_post_earnings_and_1dte_otm,
)
from src_python.env_config import get_env
from src_python.institutional_feeds import INSTITUTIONAL_FEEDS
from src_python.live_market_data import MARKET_DATA_HUB
from src_python.production_firewall_v12 import FIREWALL_V12


def build_occ_symbol(
    underlying: str,
    option_type: str,
    strike: float,
    days_ahead: int = 2,
    expiry_date: str = "",
) -> str:
    """Builds standard 21-char OCC option symbol: ROOT + YYMMDD + C/P + 8-digit strike (x1000)."""
    root = underlying.strip().upper()[:6]
    exp: date | None = None
    if expiry_date:
        try:
            exp = datetime.strptime(str(expiry_date).strip()[:10], "%Y-%m-%d").date()
        except Exception:
            exp = None
    if exp is None:
        now = datetime.now(timezone.utc).date()
        exp = now + timedelta(days=max(1, int(days_ahead)))
        while exp.weekday() != 4:  # Friday = 4
            exp += timedelta(days=1)
    cp = "C" if option_type.strip().upper().startswith("C") else "P"
    strike_int = int(round(float(strike) * 1000.0))
    return f"{root}{exp.strftime('%y%m%d')}{cp}{strike_int:08d}"


def _parse_occ_symbol(occ: str) -> dict | None:
    """Parses ROOT + YYMMDD + C/P + 8-digit strike back into components for MTM marking."""
    s = (occ or "").strip().upper()
    if len(s) < 16 or "/" in s or "+" in s:
        return None
    tail = s[-15:]
    root = s[:-15]
    try:
        exp = datetime.strptime(tail[:6], "%y%m%d").date()
        cp = "CALL" if tail[6] == "C" else "PUT"
        strike = int(tail[7:]) / 1000.0
        return {"underlying": root, "expiry": exp.isoformat(), "option_type": cp, "strike": strike}
    except Exception:
        return None


class OptionsPaperOMS:
    """Firewall-protected Single & Multi-Leg Options Paper OMS with Alpaca Paper routing, Live MTM & SQLite blotter."""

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
                    risk_note TEXT NOT NULL,
                    legs_json TEXT NOT NULL DEFAULT '[]',
                    net_type TEXT NOT NULL DEFAULT 'DEBIT',
                    max_profit_usd REAL NOT NULL DEFAULT 0.0,
                    max_loss_usd REAL NOT NULL DEFAULT 0.0,
                    mtm_unit_price REAL NOT NULL DEFAULT 0.0,
                    unrealized_pnl_usd REAL NOT NULL DEFAULT 0.0,
                    closed_at_utc TEXT NOT NULL DEFAULT '',
                    exit_unit_price REAL NOT NULL DEFAULT 0.0,
                    realized_pnl_usd REAL NOT NULL DEFAULT 0.0,
                    realized_roi_pct REAL NOT NULL DEFAULT 0.0,
                    exit_reason TEXT NOT NULL DEFAULT ''
                )
                """
            )
            existing_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(option_orders)").fetchall()
            }
            migrations = [
                ("legs_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("net_type", "TEXT NOT NULL DEFAULT 'DEBIT'"),
                ("max_profit_usd", "REAL NOT NULL DEFAULT 0.0"),
                ("max_loss_usd", "REAL NOT NULL DEFAULT 0.0"),
                ("mtm_unit_price", "REAL NOT NULL DEFAULT 0.0"),
                ("unrealized_pnl_usd", "REAL NOT NULL DEFAULT 0.0"),
                ("closed_at_utc", "TEXT NOT NULL DEFAULT ''"),
                ("exit_unit_price", "REAL NOT NULL DEFAULT 0.0"),
                ("realized_pnl_usd", "REAL NOT NULL DEFAULT 0.0"),
                ("realized_roi_pct", "REAL NOT NULL DEFAULT 0.0"),
                ("exit_reason", "TEXT NOT NULL DEFAULT ''"),
            ]
            for col_name, col_ddl in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE option_orders ADD COLUMN {col_name} {col_ddl}")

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

    def _route_alpaca_mleg(self, legs: list[dict], qty: int, net_limit_price: float) -> tuple[bool, str]:
        key = get_env("APCA_API_KEY_ID", "")
        secret = get_env("APCA_API_SECRET_KEY", "")
        if not key or not secret:
            return False, "ALPACA_KEYS_NOT_SET"
        mleg_payload = {
            "order_class": "mleg",
            "qty": str(int(qty)),
            "type": "limit",
            "limit_price": str(round(float(net_limit_price), 2)),
            "time_in_force": "day",
            "legs": [
                {
                    "symbol": lg["occ_symbol"],
                    "ratio_qty": str(int(lg.get("ratio", 1))),
                    "side": str(lg["side"]).lower(),
                    "position_intent": "buy_to_open" if str(lg["side"]).upper() == "BUY" else "sell_to_open",
                }
                for lg in legs
            ],
        }
        req = urllib.request.Request(
            "https://paper-api.alpaca.markets/v2/orders",
            data=json.dumps(mleg_payload).encode("utf-8"),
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
                return True, f"ALPACA_MLEG_ACCEPTED ({data.get('id', 'ok')[:8]})"
        except urllib.error.HTTPError as e:
            return False, f"ALPACA_MLEG_LOCAL_FALLBACK (HTTP {e.code})"
        except Exception as e:
            return False, f"ALPACA_MLEG_LOCAL_FALLBACK ({type(e).__name__})"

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
        expiry_date: str = "",
    ) -> dict:
        sym = underlying.strip().upper()
        occ = build_occ_symbol(sym, option_type, strike, expiry_date=expiry_date)
        qty = max(1, int(contracts))
        lim = max(0.01, round(float(limit_price), 2))
        notional = round(float(qty) * lim * 100.0, 2)
        ts = datetime.now(timezone.utc).isoformat()

        fw = FIREWALL_V12.validate_order(
            symbol=sym,
            side=side,
            qty=qty * 100,
            limit_price=lim,
            ref_price=lim,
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
                ok, alp_msg = self._route_alpaca_option(occ, side, qty, lim)
                if ok:
                    status = "ALPACA_ACCEPTED"
                    venue = "ALPACA_PAPER_OPTIONS"
                note = f"{note} · {alp_msg}"

        leg_record = [{
            "occ_symbol": occ,
            "side": side.upper(),
            "option_type": option_type.strip().upper(),
            "strike": round(float(strike), 2),
            "ratio": 1,
            "entry_price": lim,
        }]
        net_type = "DEBIT" if side.upper() == "BUY" else "CREDIT"
        max_loss = notional if net_type == "DEBIT" else round(notional * 3.0, 2)

        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """INSERT INTO option_orders
                (timestamp_utc, underlying, occ_symbol, structure, side, contracts, limit_price, notional_usd,
                 status, venue, risk_note, legs_json, net_type, max_profit_usd, max_loss_usd, mtm_unit_price, unrealized_pnl_usd)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ts, sym, occ, structure, side.upper(), qty, lim, notional,
                    status, venue, note, json.dumps(leg_record), net_type, 0.0, max_loss, lim, 0.0,
                ),
            )
            order_id = cur.lastrowid

        return {
            "id": order_id,
            "timestamp_utc": ts,
            "underlying": sym,
            "occ_symbol": occ,
            "structure": structure,
            "side": side.upper(),
            "contracts": qty,
            "limit_price": lim,
            "notional_usd": notional,
            "max_loss_usd": max_loss,
            "legs": leg_record,
            "status": status,
            "venue": venue,
            "risk_note": note,
        }

    def submit_multileg_options_order(
        self,
        underlying: str,
        structure: str,
        legs: list[dict],
        contracts: int = 1,
        net_limit_price: float | None = None,
        net_type: str = "DEBIT",
        expiry_date: str = "",
        days_ahead: int = 2,
        route_to_alpaca: bool = False,
        nav: float = 1_000_000.0,
    ) -> dict:
        """
        Submits an atomic 2-leg (Debit/Credit Vertical Spread) or 4-leg (Iron Condor / Strangle) ticket.
        Computes exact defined-risk capital at risk before validating through FIREWALL_V12.
        """
        sym = underlying.strip().upper()
        if not legs or len(legs) < 2:
            raise ValueError("Multi-leg options ticket requires at least 2 legs.")
        qty = max(1, int(contracts))
        norm_legs = []
        signed_debit = 0.0
        call_strikes = []
        put_strikes = []

        for lg in legs:
            l_side = str(lg.get("side", "BUY")).strip().upper()
            l_type = "CALL" if str(lg.get("option_type", "CALL")).strip().upper().startswith("C") else "PUT"
            l_strike = round(float(lg["strike"]), 2)
            l_ratio = max(1, int(lg.get("ratio", 1)))
            l_px = max(0.01, round(float(lg.get("entry_price", lg.get("limit_price", 0.50))), 2))
            l_exp = str(lg.get("expiry_date") or expiry_date)
            occ = lg.get("occ_symbol") or build_occ_symbol(sym, l_type, l_strike, days_ahead=days_ahead, expiry_date=l_exp)
            signed_debit += (1.0 if l_side == "BUY" else -1.0) * l_px * l_ratio
            if l_type == "CALL":
                call_strikes.append(l_strike)
            else:
                put_strikes.append(l_strike)
            norm_legs.append({
                "occ_symbol": occ,
                "side": l_side,
                "option_type": l_type,
                "strike": l_strike,
                "ratio": l_ratio,
                "entry_price": l_px,
            })

        inferred_type = "DEBIT" if signed_debit >= 0 else "CREDIT"
        ntype = (net_type or inferred_type).strip().upper()
        net_px = round(abs(float(net_limit_price)) if net_limit_price is not None else max(0.05, abs(signed_debit)), 2)

        call_width = (max(call_strikes) - min(call_strikes)) if len(call_strikes) >= 2 else 0.0
        put_width = (max(put_strikes) - min(put_strikes)) if len(put_strikes) >= 2 else 0.0
        wing_width = max(call_width, put_width)

        if ntype == "DEBIT":
            unit_max_loss = net_px
            unit_max_profit = max(0.0, wing_width - net_px) if wing_width > 0 else net_px * 2.0
        else:
            unit_max_loss = max(0.05, wing_width - net_px) if wing_width > 0 else net_px * 3.0
            unit_max_profit = net_px

        max_loss_usd = round(unit_max_loss * 100.0 * qty, 2)
        max_profit_usd = round(unit_max_profit * 100.0 * qty, 2)
        ts = datetime.now(timezone.utc).isoformat()

        # Validate defined-risk max loss through FIREWALL_V12
        fw = FIREWALL_V12.validate_order(
            symbol=sym,
            side="BUY" if ntype == "DEBIT" else "SELL",
            qty=qty * 100,
            limit_price=max(0.05, unit_max_loss),
            ref_price=max(0.05, unit_max_loss),
            nav=nav,
        )

        occ_summary = f"{sym}_MLEG_{len(norm_legs)}L(" + "/".join(
            f"{'+' if l['side']=='BUY' else '-'}{l['strike']:g}{l['option_type'][0]}" for l in norm_legs
        ) + ")"

        if fw["decision"] != "APPROVED":
            status = "REJECTED"
            venue = "FIREWALL_BLOCK"
            note = f"BLOCKED BY FIREWALL: {', '.join(fw['failed_rules'])}"
        else:
            status = "PAPER_FILLED"
            venue = "LOCAL_MULTILEG_PAPER"
            note = f"ATOMIC {len(norm_legs)}-LEG DEFINED-RISK TICKET · MAX LOSS ${max_loss_usd:,.2f}"
            if route_to_alpaca:
                ok, alp_msg = self._route_alpaca_mleg(norm_legs, qty, net_px if ntype == "DEBIT" else -net_px)
                if ok:
                    status = "ALPACA_MLEG_ACCEPTED"
                    venue = "ALPACA_PAPER_MLEG"
                note = f"{note} · {alp_msg}"

        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """INSERT INTO option_orders
                (timestamp_utc, underlying, occ_symbol, structure, side, contracts, limit_price, notional_usd,
                 status, venue, risk_note, legs_json, net_type, max_profit_usd, max_loss_usd, mtm_unit_price, unrealized_pnl_usd)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ts, sym, occ_summary, structure, f"NET_{ntype}", qty, net_px, max_loss_usd,
                    status, venue, note, json.dumps(norm_legs), ntype, max_profit_usd, max_loss_usd, net_px, 0.0,
                ),
            )
            order_id = cur.lastrowid

        return {
            "id": order_id,
            "timestamp_utc": ts,
            "underlying": sym,
            "occ_symbol": occ_summary,
            "structure": structure,
            "net_type": ntype,
            "contracts": qty,
            "net_limit_price": net_px,
            "notional_usd": max_loss_usd,
            "max_loss_usd": max_loss_usd,
            "max_profit_usd": max_profit_usd,
            "reward_risk_ratio": round(max_profit_usd / max(1.0, max_loss_usd), 2),
            "legs": norm_legs,
            "status": status,
            "venue": venue,
            "risk_note": note,
        }

    def _price_leg_mtm(self, leg: dict, spot: float, chain_by_occ: dict, chain_list: list[dict], cpp) -> float:
        occ = str(leg.get("occ_symbol", ""))
        if occ in chain_by_occ and chain_by_occ[occ].get("mid", 0) > 0:
            return float(chain_by_occ[occ]["mid"])

        opt_type = str(leg.get("option_type", "CALL")).upper()
        strike = float(leg.get("strike", spot))
        parsed = _parse_occ_symbol(occ)
        exp_str = parsed["expiry"] if parsed else ""

        # Match closest strike + option_type on live chain if available
        best = None
        best_dist = 1e9
        for c in chain_list:
            if str(c.get("option_type", "")).upper() != opt_type:
                continue
            d = abs(float(c.get("strike", 0.0)) - strike)
            if exp_str and str(c.get("expiry", "")) == exp_str:
                d *= 0.1
            if d < best_dist and float(c.get("mid", 0.0)) > 0:
                best_dist = d
                best = c
        if best is not None and best_dist <= max(1.0, spot * 0.01):
            return float(best["mid"])

        # Exact C++17 Black-Scholes fallback mark
        today = datetime.now(timezone.utc).date()
        if exp_str:
            try:
                dte = max(0.25, float((datetime.strptime(exp_str, "%Y-%m-%d").date() - today).days))
            except Exception:
                dte = 2.0
        else:
            dte = 2.0
        T = dte / 365.0
        iv = 0.38
        is_call = opt_type.startswith("C")
        px = cpp.black_scholes_call(spot, strike, T, 0.042, iv) if is_call else cpp.black_scholes_put(spot, strike, T, 0.042, iv)
        return max(0.01, round(float(px), 2))

    def mark_blotter_to_market(self, limit: int = 15, prefer_live: bool = True) -> dict:
        """Marks open single-leg & multi-leg tickets against live Alpaca options chain / C++17 BS."""
        rows = self.get_blotter(limit=limit)
        if not rows:
            return {"orders": [], "total_unrealized_pnl_usd": 0.0, "total_risk_usd": 0.0, "open_tickets": 0}

        MARKET_DATA_HUB.prefer_live = prefer_live
        cpp = quant_math.AnalyticalPricingEngine()
        spots: dict[str, float] = {}
        chains: dict[str, tuple[dict, list[dict]]] = {}

        total_pnl = 0.0
        total_risk = 0.0
        open_count = 0

        with sqlite3.connect(self.db_path) as conn:
            for r in rows:
                if r["status"] == "REJECTED" or str(r["status"]).startswith("CLOSED"):
                    continue
                open_count += 1
                sym = r["underlying"]
                if sym not in spots:
                    try:
                        spots[sym] = float(MARKET_DATA_HUB.get_ohlcv(sym, n_days=30)["close"][-1])
                    except Exception:
                        spots[sym] = 100.0
                    if prefer_live:
                        raw_ch = INSTITUTIONAL_FEEDS.get_alpaca_options_chain(sym, spots[sym], include_puts=True)
                        ch = raw_ch.get("contracts", []) if isinstance(raw_ch, dict) else (raw_ch or [])
                    else:
                        ch = []
                    chains[sym] = ({str(c.get("contract_symbol", "")): c for c in ch if isinstance(c, dict)}, ch)

                spot = spots[sym]
                by_occ, ch_list = chains[sym]
                try:
                    legs = json.loads(r.get("legs_json") or "[]")
                except Exception:
                    legs = []
                if not legs:
                    parsed = _parse_occ_symbol(r["occ_symbol"])
                    legs = [{
                        "occ_symbol": r["occ_symbol"],
                        "side": "BUY" if "SELL" not in r["side"] else "SELL",
                        "option_type": parsed["option_type"] if parsed else "CALL",
                        "strike": parsed["strike"] if parsed else spot,
                        "ratio": 1,
                        "entry_price": r["limit_price"],
                    }]

                signed_now = 0.0
                for lg in legs:
                    l_mark = self._price_leg_mtm(lg, spot, by_occ, ch_list, cpp)
                    lg["mtm_price"] = round(l_mark, 2)
                    mult = 1.0 if str(lg.get("side", "BUY")).upper() == "BUY" else -1.0
                    signed_now += mult * l_mark * int(lg.get("ratio", 1))

                ntype = str(r.get("net_type", "DEBIT")).upper()
                entry_net = float(r["limit_price"])
                qty = int(r["contracts"])
                if ntype == "DEBIT":
                    mtm_unit = round(max(0.0, signed_now), 2)
                    pnl_usd = round((mtm_unit - entry_net) * 100.0 * qty, 2)
                else:
                    # Credit structure: signed_now is negative (current cost to buy back)
                    buyback_cost = round(max(0.0, -signed_now), 2)
                    mtm_unit = buyback_cost
                    pnl_usd = round((entry_net - buyback_cost) * 100.0 * qty, 2)

                r["legs"] = legs
                r["spot_now"] = round(spot, 2)
                r["mtm_unit_price"] = mtm_unit
                r["unrealized_pnl_usd"] = pnl_usd
                total_pnl += pnl_usd
                total_risk += float(r.get("max_loss_usd") or r.get("notional_usd") or 0.0)

                conn.execute(
                    "UPDATE option_orders SET mtm_unit_price = ?, unrealized_pnl_usd = ? WHERE id = ?",
                    (mtm_unit, pnl_usd, r["id"]),
                )

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "open_tickets": open_count,
            "total_risk_usd": round(total_risk, 2),
            "total_unrealized_pnl_usd": round(total_pnl, 2),
            "orders": rows,
        }

    def close_due_and_t1_positions(
        self,
        force_close_event_plays: bool = False,
        profit_take_roi_pct: float = 45.0,
        stop_loss_roi_pct: float = -45.0,
        prefer_live: bool = True,
        route_to_alpaca: bool = False,
    ) -> dict:
        """
        Automated T+1 09:40 ET Paper/Broker Exit Manager:
          - Marks all open option & multi-leg tickets to market.
          - Closes due T-1 post-earnings positions, expired/EOD 0DTE tickets, profit-target winners,
            and stop-loss breached tickets with realistic 1.5% bid/ask exit slippage.
          - Persists realized exit price, realized P&L ($), realized ROI (%), and exit trigger reason.
        """
        mtm = self.mark_blotter_to_market(limit=60, prefer_live=prefer_live)
        now_dt = datetime.now(timezone.utc)
        today = now_dt.date()
        closed_now = []

        with sqlite3.connect(self.db_path) as conn:
            for r in mtm["orders"]:
                st = str(r.get("status", ""))
                if st == "REJECTED" or st.startswith("CLOSED"):
                    continue

                struct_u = str(r.get("structure", "")).upper()
                ntype = str(r.get("net_type", "DEBIT")).upper()
                entry_net = float(r.get("limit_price", 0.0))
                mtm_unit = float(r.get("mtm_unit_price", entry_net))
                qty = max(1, int(r.get("contracts", 1)))
                risk_basis = max(1.0, float(r.get("max_loss_usd") or r.get("notional_usd") or (entry_net * 100.0 * qty)))
                unreal_pnl = float(r.get("unrealized_pnl_usd", 0.0))
                curr_roi_pct = unreal_pnl / risk_basis * 100.0

                try:
                    entry_dt = datetime.fromisoformat(str(r["timestamp_utc"]).replace("Z", "+00:00"))
                    if entry_dt.tzinfo is None:
                        entry_dt = entry_dt.replace(tzinfo=timezone.utc)
                except Exception:
                    entry_dt = now_dt
                age_hours = max(0.0, (now_dt - entry_dt).total_seconds() / 3600.0)

                # Check earliest leg expiry
                legs = r.get("legs") or []
                min_exp = None
                for lg in legs:
                    parsed = _parse_occ_symbol(str(lg.get("occ_symbol", "")))
                    if parsed and parsed.get("expiry"):
                        try:
                            ed = datetime.strptime(parsed["expiry"], "%Y-%m-%d").date()
                            if min_exp is None or ed < min_exp:
                                min_exp = ed
                        except Exception:
                            pass

                reason = ""
                is_event_or_intraday = any(tok in struct_u for tok in ("1DTE", "0DTE", "EARNINGS", "T1"))
                if min_exp is not None and min_exp <= today:
                    reason = "EXPIRY_DAY_AUTO_CLOSE"
                elif ("0DTE" in struct_u) and (age_hours >= 5.5 or force_close_event_plays):
                    reason = "0DTE_SESSION_EXIT"
                elif is_event_or_intraday and (entry_dt.date() < today or age_hours >= 14.0 or force_close_event_plays):
                    reason = "T_PLUS_1_0940_POST_PRINT_EXIT"
                elif curr_roi_pct >= float(profit_take_roi_pct):
                    reason = f"PROFIT_TARGET_LOCK (+{curr_roi_pct:.1f}%)"
                elif curr_roi_pct <= float(stop_loss_roi_pct):
                    reason = f"DISCIPLINED_STOP_EXIT ({curr_roi_pct:.1f}%)"

                if not reason:
                    continue

                # Apply conservative 1.5% bid/ask exit slippage
                if ntype == "DEBIT":
                    exit_unit = round(max(0.01, mtm_unit * 0.985), 2)
                    realized_pnl = round((exit_unit - entry_net) * 100.0 * qty, 2)
                else:
                    exit_unit = round(max(0.01, mtm_unit * 1.015), 2)
                    realized_pnl = round((entry_net - exit_unit) * 100.0 * qty, 2)
                realized_roi = round(realized_pnl / risk_basis * 100.0, 2)

                broker_note = ""
                if route_to_alpaca and st == "ALPACA_ACCEPTED" and len(legs) == 1:
                    close_side = "SELL" if str(r.get("side", "BUY")).upper() == "BUY" else "BUY"
                    _, alp_msg = self._route_alpaca_option(str(r["occ_symbol"]), close_side, qty, exit_unit)
                    broker_note = f" · {alp_msg}"

                closed_ts = now_dt.isoformat()
                conn.execute(
                    """
                    UPDATE option_orders
                    SET status = 'CLOSED_AUTO_EXIT',
                        closed_at_utc = ?,
                        exit_unit_price = ?,
                        realized_pnl_usd = ?,
                        realized_roi_pct = ?,
                        exit_reason = ?,
                        mtm_unit_price = ?,
                        unrealized_pnl_usd = 0.0
                    WHERE id = ?
                    """,
                    (closed_ts, exit_unit, realized_pnl, realized_roi, reason + broker_note, exit_unit, r["id"]),
                )
                closed_now.append({
                    "id": r["id"],
                    "underlying": r["underlying"],
                    "occ_symbol": r["occ_symbol"],
                    "structure": r["structure"],
                    "contracts": qty,
                    "entry_unit_price": entry_net,
                    "exit_unit_price": exit_unit,
                    "realized_pnl_usd": realized_pnl,
                    "realized_roi_pct": realized_roi,
                    "exit_reason": reason + broker_note,
                    "closed_at_utc": closed_ts,
                })

        ledger = self.get_closed_positions_ledger(limit=30)
        return {
            "timestamp_utc": now_dt.isoformat(),
            "closed_this_cycle_count": len(closed_now),
            "closed_this_cycle": closed_now,
            "cumulative_summary": ledger["summary"],
            "recent_closed_orders": ledger["closed_orders"][:15],
        }

    def get_closed_positions_ledger(self, limit: int = 30) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM option_orders WHERE status LIKE 'CLOSED%' ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            closed = [dict(r) for r in rows]

        total_realized = sum(float(c.get("realized_pnl_usd", 0.0)) for c in closed)
        wins = [c for c in closed if float(c.get("realized_pnl_usd", 0.0)) > 0]
        avg_roi = (
            sum(float(c.get("realized_roi_pct", 0.0)) for c in closed) / len(closed)
            if closed
            else 0.0
        )
        return {
            "summary": {
                "total_closed_tickets": len(closed),
                "win_count": len(wins),
                "win_rate_pct": round(len(wins) / len(closed) * 100.0, 1) if closed else 0.0,
                "total_realized_pnl_usd": round(total_realized, 2),
                "avg_realized_roi_pct": round(avg_roi, 2),
            },
            "closed_orders": closed,
        }

    def get_blotter(self, limit: int = 15) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM option_orders ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    d["legs"] = json.loads(d.get("legs_json") or "[]")
                except Exception:
                    d["legs"] = []
                out.append(d)
            return out


OPTIONS_OMS_V17 = OptionsPaperOMS()


def dispatch_t1_earnings_alert(webhook_url: str = "", prefer_live: bool = True, top_n: int = 3) -> dict:
    """
    3:30 PM ET Institutional T-1 Earnings Phone/Discord/Slack Alert Generator:
      - Scans tomorrow's T-1 earnings calendar.
      - Runs the full 15-Pillar Earnings Play-Caller on the top `top_n` T-1 tickers.
      - Persists each T-1 prediction to the v19 Closed-Loop Auto-Grader ledger for T+1 9:40 AM ET grading.
      - Formats a crisp mobile-friendly briefing and dispatches to webhook if provided or configured in env.
    """
    cal = get_upcoming_earnings_calendar(days_ahead=3, prefer_live=prefer_live)
    t1_events = [e for e in cal["events"] if e.get("is_t_minus_1")][:top_n]
    if not t1_events:
        t1_events = cal["events"][:top_n]
    t1_syms = [e["symbol"] for e in t1_events]
    rep_dates = {e["symbol"]: str(e.get("report_date", cal["as_of_date"])) for e in t1_events}

    lines = [
        f"**ArbitrageFree Quantitative Terminal — 3:30 PM ET T-1 Earnings Play Callout ({cal['as_of_date']})**",
        f"Calendar: {cal['source']} · {cal['t_minus_1_count']} T-1 Releases Tomorrow",
        "",
    ]
    picks = []
    for sym in t1_syms:
        try:
            p = predict_post_earnings_and_1dte_otm(sym, capital=100_000.0, risk_pct=1.0, prefer_live=prefer_live)
            try:
                from src_python.closed_loop_v19 import CLOSED_LOOP_GRADER_V19
                CLOSED_LOOP_GRADER_V19.record_t1_prediction(p, report_date=rep_dates.get(sym, ""))
            except Exception:
                pass
            o = p["trade_1dte_otm"]
            sp = p["iv_crush_protected_spread"]
            picks.append({
                "symbol": sym,
                "report_date": rep_dates.get(sym, ""),
                "play_callout": p["play_callout"],
                "recommended_structure": p.get("recommended_structure", "NONE_SKIP"),
                "target": p["predicted_post_earnings_price"],
                "prob_pct": p["calibrated_dir_prob_pct"],
            })
            lines.append(
                f"• **{sym}** (${p['spot']} → **${p['predicted_post_earnings_price']}**, Prob {p['calibrated_dir_prob_pct']}%)\n"
                f"  ↳ **CALLOUT:** `{p['play_callout']}`\n"
                f"  ↳ 1DTE OTM: ${o['strike']} {o['option_type']} @ ${o['entry_premium']} (BE ${o['breakeven_price']}) | "
                f"Spread: Debit ${sp['net_debit']} (R:R {sp['reward_risk_ratio']}x, EV {sp.get('expected_value_roi_pct', 0):+.1f}%)"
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
