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

    def compute_book_greeks_and_roll_advisor(
        self,
        nav: float = 100_000.0,
        include_equity_oms: bool = True,
        prefer_live: bool = True,
    ) -> dict:
        """
        Live Portfolio-Level Options & Equity Book Greeks Aggregator + Auto-Roll & Delta-Hedge Advisor:
          - Aggregates Net Delta (shares & $), SPY Beta-Weighted Delta, 1% Dollar Gamma, 1-pt Dollar Vega,
            Daily Dollar Theta, and Overnight Charm Shares across all open option & multi-leg tickets.
          - Evaluates every open ticket for Roll-Up-and-Out / Roll-Down-and-Out (|Delta| >= 0.62 or ROI >= +55%),
            Theta-Shield Roll (DTE <= 5), or Stop-Loss Exit, with exact new strike, expiry, OCC, and cash harvested.
          - Computes exact SPY share & 21-DTE SPY OTM option hedge tickets to neutralize directional beta risk.
        """
        from src_python.alpha_engine import _next_friday_expiry, _snap_option_strike
        from src_python.live_market_data import UNIVERSE_BY_SYMBOL

        mtm = self.mark_blotter_to_market(limit=50, prefer_live=prefer_live)
        MARKET_DATA_HUB.prefer_live = prefer_live
        cpp = quant_math.AnalyticalPricingEngine()
        today = datetime.now(timezone.utc).date()
        rate = 0.043

        try:
            spy_spot = float(MARKET_DATA_HUB.get_ohlcv("SPY", n_days=25)["close"][-1])
        except Exception:
            spy_spot = 598.40
        try:
            qqq_spot = float(MARKET_DATA_HUB.get_ohlcv("QQQ", n_days=25)["close"][-1])
        except Exception:
            qqq_spot = 514.20

        tot_opt_delta_sh = 0.0
        tot_opt_delta_usd = 0.0
        tot_spy_bwd_sh = 0.0
        tot_gamma_1pct_usd = 0.0
        tot_vega_1pt_usd = 0.0
        tot_theta_daily_usd = 0.0
        tot_charm_daily_sh = 0.0

        advisories = []

        for r in mtm.get("orders", []):
            st = str(r.get("status", ""))
            if st == "REJECTED" or st.startswith("CLOSED"):
                continue

            sym = str(r["underlying"]).upper()
            spot = float(r.get("spot_now") or 100.0)
            meta = UNIVERSE_BY_SYMBOL.get(sym, {})
            base_iv = float(meta.get("base_vol", 0.40))
            beta_est = 1.0 if sym == "SPY" else float(min(2.1, max(0.55, base_iv / 0.24)))

            qty = max(1, int(r.get("contracts", 1)))
            legs = r.get("legs") or []
            entry_net = float(r.get("limit_price", 0.0))
            mtm_unit = float(r.get("mtm_unit_price", entry_net))
            unreal_pnl = float(r.get("unrealized_pnl_usd", 0.0))
            risk_basis = max(1.0, float(r.get("max_loss_usd") or r.get("notional_usd") or (entry_net * 100.0 * qty)))
            roi_pct = round(unreal_pnl / risk_basis * 100.0, 2)

            pos_delta_sh = 0.0
            pos_delta_usd = 0.0
            pos_gamma_1pct = 0.0
            pos_vega_1pt = 0.0
            pos_theta_day = 0.0
            pos_charm_sh = 0.0
            primary_unit_delta = 0.0
            primary_iv = base_iv
            min_rem_dte = 21

            for idx_lg, lg in enumerate(legs):
                occ = str(lg.get("occ_symbol", ""))
                parsed = _parse_occ_symbol(occ)
                exp_iso = parsed["expiry"] if parsed else ""
                if exp_iso:
                    try:
                        rem_dte = max(0, (datetime.strptime(exp_iso, "%Y-%m-%d").date() - today).days)
                    except Exception:
                        rem_dte = 7
                else:
                    rem_dte = 7
                min_rem_dte = min(min_rem_dte, rem_dte)
                T = max(0.5 / 365.0, rem_dte / 365.0)
                strike = float(lg.get("strike") or (parsed["strike"] if parsed else spot))
                is_call = str(lg.get("option_type", "CALL")).upper().startswith("C")
                leg_px = float(lg.get("mtm_price") or entry_net)

                iv_leg = base_iv
                if 0.03 < leg_px < spot * 0.65 and rem_dte >= 1:
                    try:
                        solved = float(cpp.implied_volatility(leg_px, spot, strike, T, rate, is_call))
                        if 0.06 <= solved <= 2.20:
                            iv_leg = solved
                    except Exception:
                        pass

                g = cpp.black_scholes_greeks(spot, strike, T, rate, iv_leg, is_call)
                sign = 1.0 if str(lg.get("side", "BUY")).upper() == "BUY" else -1.0
                mult = sign * max(1, int(lg.get("ratio", 1))) * qty

                if idx_lg == 0:
                    primary_unit_delta = float(g.delta) * sign
                    primary_iv = iv_leg

                d_sh = float(g.delta) * 100.0 * mult
                pos_delta_sh += d_sh
                pos_delta_usd += d_sh * spot
                # Dollar delta change for +1% underlying move
                pos_gamma_1pct += float(g.gamma) * (0.01 * spot) * spot * 100.0 * mult
                pos_vega_1pt += (float(g.vega) * 0.01) * 100.0 * mult
                pos_theta_day += (float(g.theta) / 365.0) * 100.0 * mult
                pos_charm_sh += (float(g.charm) / 365.0) * 100.0 * mult

            tot_opt_delta_sh += pos_delta_sh
            tot_opt_delta_usd += pos_delta_usd
            tot_spy_bwd_sh += (pos_delta_usd * beta_est) / max(1.0, spy_spot)
            tot_gamma_1pct_usd += pos_gamma_1pct
            tot_vega_1pt_usd += pos_vega_1pt
            tot_theta_daily_usd += pos_theta_day
            tot_charm_daily_sh += pos_charm_sh

            # Auto-Roll & Lifecycle Decision Logic
            roll_plan = None
            is_single_long = len(legs) == 1 and str(legs[0].get("side", "BUY")).upper() == "BUY"
            first_type = str(legs[0].get("option_type", "CALL")).upper() if legs else "CALL"
            is_call_first = first_type.startswith("C")

            if is_single_long and (abs(primary_unit_delta) >= 0.62 or roi_pct >= 55.0):
                action_code = "ROLL_UP_AND_OUT" if is_call_first else "ROLL_DOWN_AND_OUT"
                new_exp, new_dte = _next_friday_expiry(max(21, min_rem_dte + 14))
                T_new = new_dte / 365.0
                otm_dist = min(0.085, max(0.02, 0.40 * primary_iv * (T_new ** 0.5)))
                raw_k = spot * (1.0 + otm_dist if is_call_first else 1.0 - otm_dist)
                new_k = _snap_option_strike(raw_k, spot)
                if is_call_first and new_k <= spot:
                    new_k = _snap_option_strike(spot * 1.022, spot)
                elif (not is_call_first) and new_k >= spot:
                    new_k = _snap_option_strike(spot * 0.978, spot)
                new_px = max(
                    0.12,
                    round(
                        float(
                            cpp.black_scholes_call(spot, new_k, T_new, rate, primary_iv)
                            if is_call_first
                            else cpp.black_scholes_put(spot, new_k, T_new, rate, primary_iv)
                        ),
                        2,
                    ),
                )
                new_occ = build_occ_symbol(sym, first_type, new_k, expiry_date=new_exp)
                cash_harvested = round((mtm_unit * 0.985 - new_px) * 100.0 * qty, 2)
                roll_plan = {
                    "new_strike": new_k,
                    "new_expiry_date": new_exp,
                    "new_dte_days": new_dte,
                    "new_occ_symbol": new_occ,
                    "new_entry_premium": new_px,
                    "cash_harvested_usd": cash_harvested,
                    "summary": f"Roll to ${new_k:g} {first_type} ({new_exp}) @ ${new_px:.2f} · Lock ${cash_harvested:+,.2f} cash",
                }
                guidance = f"|Δ|={abs(primary_unit_delta):.2f} / ROI {roi_pct:+.1f}%: harvest intrinsic gain & reset convex ~0.36Δ OTM exposure."
            elif is_single_long and min_rem_dte <= 5 and roi_pct > -45.0:
                action_code = "ROLL_OUT_THETA_SHIELD"
                new_exp, new_dte = _next_friday_expiry(22)
                T_new = new_dte / 365.0
                otm_dist = min(0.075, max(0.018, 0.38 * primary_iv * (T_new ** 0.5)))
                new_k = _snap_option_strike(spot * (1.0 + otm_dist if is_call_first else 1.0 - otm_dist), spot)
                new_px = max(
                    0.12,
                    round(
                        float(
                            cpp.black_scholes_call(spot, new_k, T_new, rate, primary_iv)
                            if is_call_first
                            else cpp.black_scholes_put(spot, new_k, T_new, rate, primary_iv)
                        ),
                        2,
                    ),
                )
                new_occ = build_occ_symbol(sym, first_type, new_k, expiry_date=new_exp)
                roll_debit = round((new_px - mtm_unit * 0.985) * 100.0 * qty, 2)
                roll_plan = {
                    "new_strike": new_k,
                    "new_expiry_date": new_exp,
                    "new_dte_days": new_dte,
                    "new_occ_symbol": new_occ,
                    "new_entry_premium": new_px,
                    "cash_harvested_usd": -roll_debit,
                    "summary": f"Extend +21D to ${new_k:g} {first_type} ({new_exp}) @ ${new_px:.2f}",
                }
                guidance = f"Only {min_rem_dte} DTE left (Theta ${pos_theta_day:,.2f}/day): roll out +21D to escape terminal decay."
            elif len(legs) >= 2 and roi_pct >= 50.0:
                action_code = "TAKE_SPREAD_PROFIT"
                guidance = f"Multi-leg structure at {roi_pct:+.1f}% ROI — lock spread gains before pin/gamma reversal."
            elif roi_pct <= -45.0:
                action_code = "CUT_STOP_LOSS"
                guidance = f"Position breached -45% stop threshold ({roi_pct:+.1f}%) — close to preserve risk budget."
            else:
                action_code = "HOLD_OPTIMAL_ZONE"
                guidance = f"Healthy convexity (|Δ|={abs(primary_unit_delta):.2f}, {min_rem_dte} DTE, ROI {roi_pct:+.1f}%)."

            advisories.append({
                "order_id": r["id"],
                "underlying": sym,
                "occ_symbol": r["occ_symbol"],
                "structure": r["structure"],
                "contracts": qty,
                "spot_now": round(spot, 2),
                "rem_dte_days": min_rem_dte,
                "entry_unit_price": entry_net,
                "mtm_unit_price": mtm_unit,
                "unrealized_pnl_usd": unreal_pnl,
                "roi_pct": roi_pct,
                "unit_delta": round(primary_unit_delta, 3),
                "net_delta_shares": round(pos_delta_sh, 1),
                "net_gamma_1pct_usd": round(pos_gamma_1pct, 2),
                "net_vega_1pt_usd": round(pos_vega_1pt, 2),
                "net_theta_daily_usd": round(pos_theta_day, 2),
                "advisory_action": action_code,
                "guidance": guidance,
                "roll_plan": roll_plan,
            })

        # Optional Equity OMS Delta aggregation
        eq_delta_sh = 0.0
        eq_delta_usd = 0.0
        eq_spy_bwd_sh = 0.0
        if include_equity_oms:
            try:
                from src_python.oms_engine import OMS_ENGINE
                eq_blot = OMS_ENGINE.get_blotter(limit=25)
                net_by_sym: dict[str, int] = {}
                px_by_sym: dict[str, float] = {}
                for eo in eq_blot.get("orders", []):
                    if eo.get("status") not in ("FILLED", "ALPACA_ACCEPTED"):
                        continue
                    esym = str(eo["symbol"]).upper()
                    signed_q = int(eo["quantity"]) * (1 if str(eo["side"]).upper() == "BUY" else -1)
                    net_by_sym[esym] = net_by_sym.get(esym, 0) + signed_q
                    px_by_sym[esym] = float(eo.get("fill_price") or eo.get("spot_price") or 100.0)
                for esym, net_q in net_by_sym.items():
                    if net_q == 0:
                        continue
                    epx = px_by_sym[esym]
                    ebeta = 1.0 if esym == "SPY" else float(min(2.0, max(0.6, float(UNIVERSE_BY_SYMBOL.get(esym, {}).get("base_vol", 0.32)) / 0.24)))
                    eq_delta_sh += net_q
                    eq_delta_usd += net_q * epx
                    eq_spy_bwd_sh += (net_q * epx * ebeta) / max(1.0, spy_spot)
            except Exception:
                pass

        total_bwd_spy_sh = round(tot_spy_bwd_sh + eq_spy_bwd_sh, 1)
        total_delta_usd = round(tot_opt_delta_usd + eq_delta_usd, 2)
        qqq_equiv_sh = round(total_bwd_spy_sh * (spy_spot / max(1.0, qqq_spot)) * 0.88, 1)

        # Portfolio SPY / QQQ Delta & Tail-Vega Hedge Recommendation
        hedge_spy_shares = -int(round(total_bwd_spy_sh))
        spy_exp, spy_dte = _next_friday_expiry(21)
        T_spy = spy_dte / 365.0
        hedge_is_put = total_bwd_spy_sh > 0
        spy_opt_type = "PUT" if hedge_is_put else "CALL"
        spy_k = _snap_option_strike(spy_spot * (0.98 if hedge_is_put else 1.02), spy_spot)
        g_spy = cpp.black_scholes_greeks(spy_spot, spy_k, T_spy, rate, 0.16, not hedge_is_put)
        spy_opt_px = max(0.25, round(float(g_spy.price), 2))
        spy_opt_delta = max(0.15, abs(float(g_spy.delta)))
        spy_opt_contracts = max(1, int(round(abs(total_bwd_spy_sh) / (spy_opt_delta * 100.0))))

        if abs(hedge_spy_shares) >= 15:
            eq_side = "SELL" if hedge_spy_shares < 0 else "BUY"
            hedge_status = "HEDGE_RECOMMENDED"
            hedge_summary = (
                f"{eq_side} {abs(hedge_spy_shares)} sh SPY @ ${spy_spot:.2f} "
                f"(or BUY {spy_opt_contracts}x SPY ${spy_k:g} {spy_opt_type} {spy_exp} @ ${spy_opt_px:.2f}) "
                f"to neutralize {total_bwd_spy_sh:+.1f} SPY-equiv beta-weighted delta."
            )
        else:
            eq_side = "NONE"
            hedge_status = "DELTA_BALANCED"
            hedge_summary = f"Book near delta-neutral ({total_bwd_spy_sh:+.1f} SPY-equiv sh within ±15 sh tolerance)."

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "nav_usd": nav,
            "spy_spot": round(spy_spot, 2),
            "qqq_spot": round(qqq_spot, 2),
            "open_option_tickets": len(advisories),
            "book_greeks": {
                "options_delta_shares": round(tot_opt_delta_sh, 1),
                "equity_oms_delta_shares": round(eq_delta_sh, 1),
                "net_delta_dollars": total_delta_usd,
                "spy_beta_weighted_delta_shares": total_bwd_spy_sh,
                "qqq_equiv_delta_shares": qqq_equiv_sh,
                "net_gamma_1pct_usd": round(tot_gamma_1pct_usd, 2),
                "net_vega_1pt_usd": round(tot_vega_1pt_usd, 2),
                "net_theta_daily_usd": round(tot_theta_daily_usd, 2),
                "net_charm_daily_shares": round(tot_charm_daily_sh, 2),
            },
            "hedge_recommendation": {
                "status": hedge_status,
                "equity_hedge_side": eq_side,
                "spy_shares_to_trade": abs(hedge_spy_shares),
                "option_hedge": {
                    "underlying": "SPY",
                    "option_type": spy_opt_type,
                    "strike": spy_k,
                    "expiry_date": spy_exp,
                    "dte_days": spy_dte,
                    "occ_symbol": build_occ_symbol("SPY", spy_opt_type, spy_k, expiry_date=spy_exp),
                    "contracts": spy_opt_contracts if abs(hedge_spy_shares) >= 15 else 0,
                    "entry_premium": spy_opt_px,
                },
                "summary": hedge_summary,
            },
            "position_advisories": advisories,
        }

    def execute_option_roll(
        self,
        order_id: int,
        route_to_alpaca: bool = False,
        prefer_live: bool = True,
    ) -> dict:
        """
        Atomically closes an existing open single-leg option ticket (locking realized P&L into
        the closed ledger) and opens the recommended rolled OTM +21 DTE replacement contract.
        """
        from src_python.alpha_engine import _next_friday_expiry, _snap_option_strike
        from src_python.live_market_data import UNIVERSE_BY_SYMBOL

        book = self.compute_book_greeks_and_roll_advisor(include_equity_oms=False, prefer_live=prefer_live)
        adv = next((a for a in book["position_advisories"] if int(a["order_id"]) == int(order_id)), None)
        if adv is None:
            raise ValueError(f"Open option ticket #{order_id} not found.")

        sym = adv["underlying"]
        spot = float(adv["spot_now"])
        qty = max(1, int(adv["contracts"]))
        entry_net = float(adv["entry_unit_price"])
        mtm_unit = float(adv["mtm_unit_price"])
        exit_unit = round(max(0.01, mtm_unit * 0.985), 2)
        realized_pnl = round((exit_unit - entry_net) * 100.0 * qty, 2)
        realized_roi = round(realized_pnl / max(1.0, entry_net * 100.0 * qty) * 100.0, 2)

        rp = adv.get("roll_plan")
        if rp is None:
            # Construct a clean +21 DTE ~0.35 |delta| OTM roll even if manually triggered early
            parsed = _parse_occ_symbol(adv["occ_symbol"])
            opt_type = parsed["option_type"] if parsed else "CALL"
            is_call = opt_type == "CALL"
            iv = float(UNIVERSE_BY_SYMBOL.get(sym, {}).get("base_vol", 0.40))
            new_exp, new_dte = _next_friday_expiry(22)
            T_new = new_dte / 365.0
            otm_dist = min(0.08, max(0.02, 0.40 * iv * (T_new ** 0.5)))
            new_k = _snap_option_strike(spot * (1.0 + otm_dist if is_call else 1.0 - otm_dist), spot)
            if is_call and new_k <= spot:
                new_k = _snap_option_strike(spot * 1.02, spot)
            elif (not is_call) and new_k >= spot:
                new_k = _snap_option_strike(spot * 0.98, spot)
            cpp = quant_math.AnalyticalPricingEngine()
            new_px = max(
                0.12,
                round(
                    float(
                        cpp.black_scholes_call(spot, new_k, T_new, 0.043, iv)
                        if is_call
                        else cpp.black_scholes_put(spot, new_k, T_new, 0.043, iv)
                    ),
                    2,
                ),
            )
            rp = {
                "new_strike": new_k,
                "new_expiry_date": new_exp,
                "new_dte_days": new_dte,
                "new_occ_symbol": build_occ_symbol(sym, opt_type, new_k, expiry_date=new_exp),
                "new_entry_premium": new_px,
                "cash_harvested_usd": round((exit_unit - new_px) * 100.0 * qty, 2),
            }
        else:
            parsed = _parse_occ_symbol(rp["new_occ_symbol"])
            opt_type = parsed["option_type"] if parsed else "CALL"

        closed_ts = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE option_orders
                SET status = 'CLOSED_ROLLED',
                    closed_at_utc = ?,
                    exit_unit_price = ?,
                    realized_pnl_usd = ?,
                    realized_roi_pct = ?,
                    exit_reason = ?,
                    mtm_unit_price = ?,
                    unrealized_pnl_usd = 0.0
                WHERE id = ?
                """,
                (
                    closed_ts,
                    exit_unit,
                    realized_pnl,
                    realized_roi,
                    f"ROLLED_TO_{rp['new_occ_symbol']}",
                    exit_unit,
                    int(order_id),
                ),
            )

        new_ticket = self.submit_options_order(
            underlying=sym,
            option_type=opt_type,
            strike=float(rp["new_strike"]),
            contracts=qty,
            limit_price=float(rp["new_entry_premium"]),
            structure="ROLLED_OTM_SWING",
            side="BUY",
            route_to_alpaca=route_to_alpaca,
            expiry_date=str(rp["new_expiry_date"]),
        )

        return {
            "closed_order_id": int(order_id),
            "exit_unit_price": exit_unit,
            "realized_pnl_usd": realized_pnl,
            "realized_roi_pct": realized_roi,
            "cash_harvested_usd": rp["cash_harvested_usd"],
            "new_rolled_order": new_ticket,
        }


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
