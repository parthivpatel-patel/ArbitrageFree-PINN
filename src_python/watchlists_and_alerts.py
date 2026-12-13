import json
import sqlite3
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from src_python.alpha_engine import InstitutionalAlphaEngine
from src_python.env_config import get_env


DEFAULT_WL_DB = Path(__file__).resolve().parent.parent / "data" / "watchlists.db"

SEED_WATCHLISTS = {
    "Mag 7 & AI": ["NVDA", "MSFT", "AAPL", "META", "AMZN", "GOOGL", "TSLA"],
    "Semiconductors": ["NVDA", "AVGO", "AMD", "QCOM", "TSM", "ASML", "SMH"],
    "Wall Street & Macro": ["JPM", "GS", "MS", "BAC", "SPY", "QQQ", "TLT", "GLD"],
}


class WatchlistAndAlertEngine:
    """
    Persistent SQLite Custom Watchlists + Pre-Market / On-Demand Institutional Alert Dispatcher
    supporting Discord, Slack, and custom JSON webhooks.
    """

    def __init__(self, db_path: str | Path = DEFAULT_WL_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS watchlists (
                    name TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    added_utc TEXT NOT NULL,
                    PRIMARY KEY (name, symbol)
                )
            """)
            count = conn.execute("SELECT COUNT(*) FROM watchlists").fetchone()[0]
            if count == 0:
                now = datetime.now(timezone.utc).isoformat()
                for wl_name, syms in SEED_WATCHLISTS.items():
                    for sym in syms:
                        conn.execute(
                            "INSERT OR IGNORE INTO watchlists (name, symbol, added_utc) VALUES (?, ?, ?)",
                            (wl_name, sym, now),
                        )
            conn.commit()

    def list_watchlists(self) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT name, symbol FROM watchlists ORDER BY name, symbol").fetchall()
        grouped: dict[str, list[str]] = {}
        for name, sym in rows:
            grouped.setdefault(name, []).append(sym)
        return {"watchlists": grouped}

    def add_symbol(self, name: str, symbol: str) -> dict:
        name = name.strip() or "My Watchlist"
        sym = symbol.strip().upper()
        if not sym:
            return self.list_watchlists()
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO watchlists (name, symbol, added_utc) VALUES (?, ?, ?)",
                (name, sym, now),
            )
            conn.commit()
        return self.list_watchlists()

    def remove_symbol(self, name: str, symbol: str) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM watchlists WHERE name = ? AND symbol = ?", (name.strip(), symbol.strip().upper()))
            conn.commit()
        return self.list_watchlists()

    def dispatch_alpha_briefing(self, webhook_url: str = "", prefer_live: bool = True, top_n: int = 4) -> dict:
        """
        Generates a formatted institutional Pre-Market / Live Alpha Briefing (Entry, SL, PT1, PT2, R:R)
        and optionally dispatches it to a Discord / Slack webhook URL.
        """
        url = (webhook_url or get_env("ALERT_WEBHOOK_URL")).strip()
        engine = InstitutionalAlphaEngine(prefer_live=prefer_live)
        scan = engine.scan_universe(include_news=True)
        actionable = [s for s in scan["signals"] if s["side"] != "NEUTRAL"][:top_n]

        lines = [
            f"**ARBITRAGEFREE // PINN — Institutional Alpha Briefing ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})**",
            f"Feeds: {', '.join(scan['data_sources'])}",
            "",
        ]
        for s in actionable:
            flag = " [EARNINGS BLACKOUT -50% SIZE]" if s.get("earnings_blackout") else ""
            lines.append(
                f"• **{s['symbol']}** `{s['action']}`{flag} | Spot `${s['spot']}` | Entry `${s['entry_price']}` | "
                f"SL `${s['stop_loss']}` | PT1 `${s['pt1']}` | PT2 `${s['pt2']}` | R:R `{s['risk_reward']}:1` | Conv `{s['conviction']}%`"
            )

        message = "\n".join(lines)
        dispatched = False
        status_note = "PREVIEW GENERATED (Set Discord/Slack Webhook URL to auto-send)"

        if url.startswith("http://") or url.startswith("https://"):
            payload = {"content": message, "text": message}
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "ArbitrageFree-PINN/5.0"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=4.0) as resp:
                    dispatched = 200 <= resp.status < 300
                    status_note = f"DISPATCHED TO WEBHOOK (HTTP {resp.status})"
            except Exception as exc:
                status_note = f"WEBHOOK ERROR: {type(exc).__name__}"

        return {
            "dispatched": dispatched,
            "status_note": status_note,
            "ticket_count": len(actionable),
            "briefing_text": message,
        }


WATCHLIST_ENGINE = WatchlistAndAlertEngine()
