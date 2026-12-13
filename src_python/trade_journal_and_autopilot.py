from datetime import datetime, timezone
from src_python.alpha_engine import InstitutionalAlphaEngine
from src_python.macro_regime_ensemble import evaluate_macro_regime_gate
from src_python.oms_engine import OMS_ENGINE
from src_python.watchlists_and_alerts import WATCHLIST_ENGINE


def get_realized_trade_journal() -> dict:
    """
    Closed-Loop Realized Trade Journal & Execution Attribution:
    Merges closed orders from the live Alpaca Paper Trading API (`GET /v2/orders?status=closed`)
    with the local SQLite OMS blotter to measure realized execution quality & slippage.
    """
    alp_orders = OMS_ENGINE._alpaca_request("/orders?status=closed&limit=40")
    realized = []
    source = "LOCAL_OMS_BLOTTER"

    if isinstance(alp_orders, list) and len(alp_orders) > 0:
        source = "LIVE_ALPACA_CLOSED_ORDERS"
        for o in alp_orders:
            if o.get("status") != "filled":
                continue
            qty = float(o.get("filled_qty") or o.get("qty") or 0.0)
            avg_px = float(o.get("filled_avg_price") or 0.0)
            lim_px = float(o.get("limit_price") or avg_px)
            slip_bps = ((avg_px - lim_px) / max(lim_px, 1e-6) * 10_000.0) if lim_px > 0 else 0.0
            realized.append({
                "timestamp": str(o.get("filled_at") or o.get("updated_at") or "")[:19].replace("T", " "),
                "symbol": str(o.get("symbol", "")).upper(),
                "side": str(o.get("side", "")).upper(),
                "qty": qty,
                "fill_price": round(avg_px, 2),
                "notional": round(qty * avg_px, 2),
                "order_type": str(o.get("type", "market")).upper(),
                "slippage_bps": round(slip_bps, 2),
                "venue": "ALPACA_PAPER",
            })

    if not realized:
        blotter = OMS_ENGINE.get_blotter(limit=40)
        for o in blotter.get("orders", []):
            if o["status"] in ("FILLED", "ALPACA_ACCEPTED"):
                slip_bps = ((o["fill_price"] - o["limit_price"]) / max(o["limit_price"], 1e-6)) * 10_000.0
                realized.append({
                    "timestamp": o["timestamp_utc"],
                    "symbol": o["symbol"],
                    "side": o["side"],
                    "qty": o["quantity"],
                    "fill_price": o["fill_price"],
                    "notional": o["notional"],
                    "order_type": o["algo"],
                    "slippage_bps": round(slip_bps, 2),
                    "venue": "OMS_SQLITE",
                })

    buy_notional = sum(r["notional"] for r in realized if r["side"] == "BUY")
    sell_notional = sum(r["notional"] for r in realized if r["side"] == "SELL")
    avg_slip = round(sum(abs(r["slippage_bps"]) for r in realized) / max(1, len(realized)), 2)

    return {
        "source": source,
        "total_filled_orders": len(realized),
        "buy_notional": round(buy_notional, 2),
        "sell_notional": round(sell_notional, 2),
        "avg_abs_slippage_bps": avg_slip,
        "trades": realized[:25],
    }


class AutopilotExecutionEngine:
    """
    Opt-In, Kill-Switch-Protected Autonomous Paper-Trading Loop.
    Strictly DISARMED (`armed = False`) by default so no trades are ever sent without explicit user arming.
    Supports `dry_run=True` simulation preview at any time.
    """

    def __init__(self):
        self.armed = False
        self.max_positions_per_cycle = 3
        self.last_run_utc: str | None = None
        self.last_summary: dict | None = None

    def status(self) -> dict:
        return {
            "armed": self.armed,
            "kill_switch_active": OMS_ENGINE.kill_switch_active,
            "max_positions_per_cycle": self.max_positions_per_cycle,
            "last_run_utc": self.last_run_utc,
            "last_summary": self.last_summary,
        }

    def set_armed(self, armed: bool) -> dict:
        self.armed = bool(armed)
        return self.status()

    def run_cycle(self, dry_run: bool = True, prefer_live: bool = True, webhook_url: str = "") -> dict:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        self.last_run_utc = now

        if OMS_ENGINE.kill_switch_active:
            res = {"timestamp_utc": now, "mode": "HALTED", "reason": "Kill-Switch is ACTIVE", "actions": []}
            self.last_summary = res
            return res

        # Enforce safety: live Alpaca routing ONLY if user explicitly armed Autopilot AND dry_run=False
        execute_live = (not dry_run) and self.armed
        gate = evaluate_macro_regime_gate(prefer_live=prefer_live)
        mult = gate["exposure_multiplier"]

        acct = OMS_ENGINE.get_alpaca_paper_account()
        nav = float(acct.get("equity") or OMS_ENGINE.nav)

        engine = InstitutionalAlphaEngine(prefer_live=prefer_live)
        scan = engine.scan_universe(portfolio_capital=nav * mult, risk_per_trade_pct=1.0, include_news=True)

        candidates = [
            s for s in scan["signals"]
            if s["side"] != "NEUTRAL" and not s.get("earnings_blackout", False) and s["suggested_shares"] >= 1
        ][: self.max_positions_per_cycle]

        actions = []
        for s in candidates:
            side = "BUY" if s["side"] == "LONG" else "SELL"
            qty = max(1, int(s["suggested_shares"]))
            if execute_live:
                order = OMS_ENGINE.submit_order(
                    symbol=s["symbol"],
                    side=side,
                    quantity=qty,
                    spot_price=s["spot"],
                    limit_price=s["entry_price"],
                    stop_loss=s["stop_loss"],
                    pt1=s["pt1"],
                    pt2=s["pt2"],
                    algo="AUTOPILOT_BRACKET",
                    slices=4,
                    route_to_alpaca=True,
                )
                actions.append({
                    "symbol": s["symbol"],
                    "side": side,
                    "qty": qty,
                    "entry": s["entry_price"],
                    "sl": s["stop_loss"],
                    "pt2": s["pt2"],
                    "status": order["status"],
                    "note": order["risk_note"],
                })
            else:
                actions.append({
                    "symbol": s["symbol"],
                    "side": side,
                    "qty": qty,
                    "entry": s["entry_price"],
                    "sl": s["stop_loss"],
                    "pt2": s["pt2"],
                    "status": "DRY_RUN_PREVIEW",
                    "note": f"Macro Gate {gate['regime']} ({mult}x) · Would route {side} {qty} {s['symbol']}",
                })

        if webhook_url:
            WATCHLIST_ENGINE.dispatch_alpha_briefing(webhook_url=webhook_url, prefer_live=prefer_live, top_n=len(candidates) or 3)

        res = {
            "timestamp_utc": now,
            "mode": "LIVE_ALPACA_PAPER" if execute_live else "DRY_RUN_PREVIEW",
            "macro_regime": gate["regime"],
            "exposure_multiplier": mult,
            "nav_used": round(nav, 2),
            "actions": actions,
        }
        self.last_summary = res
        return res


AUTOPILOT_ENGINE = AutopilotExecutionEngine()
