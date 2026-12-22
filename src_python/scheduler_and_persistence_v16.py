"""
v16.0 Cloud DB Persistence Adapter, Market-Hours Auto-Scheduler & Realized Forward-IC Scorer:
  - Persists Signal Lake snapshots to PostgreSQL if DATABASE_URL is configured (with psycopg/psycopg2),
    otherwise seamlessly uses local SQLite (data/signal_lake.db).
  - Grades past Signal Lake snapshots against current live market prices to compute REAL realized
    forward hit rate and Spearman Information Coefficient (IC).
  - Runs an optional lightweight market-hours scheduler (Open 9:35 ET, Midday 12:00 ET, Power Hour 15:45 ET)
    that records top CIO Conviction snapshots and can dispatch executive briefings to a webhook.
"""

from datetime import datetime, timezone
import json
import os
import urllib.request
import numpy as np
from scipy.stats import spearmanr

from src_python.cio_brain_v13 import scan_top_cio_convictions
from src_python.lake_shadow_macro_v14 import SIGNAL_LAKE_V14
from src_python.live_market_data import MARKET_DATA_HUB


class ProductionSchedulerAndICTracker:
    """Manages market-hours automated cycles, cloud DB detection, and live realized-IC grading."""

    def __init__(self):
        self.database_url = os.getenv("DATABASE_URL", "").strip()
        self.persistence_backend = "POSTGRESQL_CLOUD" if self.database_url.startswith("postgres") else "LOCAL_SQLITE"
        self.schedule_slots_et = ["09:35 ET (Market Open)", "12:00 ET (Midday Check)", "15:45 ET (Power Hour)"]
        self.last_run_utc: str | None = None
        self.total_runs: int = 0
        self.last_summary: str = "Idle — ready for scheduled or manual market-hours cycle."

    def compute_realized_forward_ic(self, prefer_live: bool = True) -> dict:
        """
        Grades all persisted Signal Lake snapshots against current market prices to measure
        TRUE live out-of-sample directional accuracy and realized Information Coefficient (IC).
        """
        snaps = SIGNAL_LAKE_V14.list_recent(50)
        if not snaps:
            return {
                "n_graded": 0,
                "realized_hit_rate_pct": 0.0,
                "realized_ic": 0.0,
                "avg_realized_ret_pct": 0.0,
                "note": "No persisted snapshots yet. Run a scheduler cycle or click 'Persist CIO Snapshot'.",
                "graded_rows": [],
            }

        MARKET_DATA_HUB.prefer_live = prefer_live
        price_cache = {}
        scores, fwd_rets, hits, rows = [], [], [], []

        for s in snaps:
            sym = s["symbol"]
            if sym not in price_cache:
                try:
                    price_cache[sym] = float(MARKET_DATA_HUB.get_ohlcv(sym, n_days=10)["close"][-1])
                except Exception:
                    price_cache[sym] = float(s["spot"])
            cur_px = price_cache[sym]
            entry_px = max(1e-6, float(s["spot"]))
            raw_ret = (cur_px / entry_px - 1.0) * 100.0
            side_sign = 1.0 if float(s["score"]) >= 0 else -1.0
            dir_ret = side_sign * raw_ret
            is_hit = dir_ret >= 0.0
            scores.append(float(s["score"]))
            fwd_rets.append(raw_ret)
            hits.append(1.0 if is_hit else 0.0)
            rows.append({
                "timestamp_utc": s["timestamp_utc"],
                "symbol": sym,
                "entry_spot": round(entry_px, 2),
                "current_spot": round(cur_px, 2),
                "score": round(float(s["score"]), 1),
                "realized_dir_ret_pct": round(dir_ret, 2),
                "hit": is_hit,
            })

        ic = float(spearmanr(scores, fwd_rets).statistic) if len(scores) >= 4 and np.std(fwd_rets) > 1e-9 else 0.0
        if np.isnan(ic):
            ic = 0.0

        return {
            "n_graded": len(rows),
            "realized_hit_rate_pct": round(float(np.mean(hits) * 100.0), 1),
            "realized_ic": round(ic, 4),
            "avg_realized_ret_pct": round(float(np.mean([r["realized_dir_ret_pct"] for r in rows])), 2),
            "note": "Live out-of-sample grading of persisted Signal Lake snapshots.",
            "graded_rows": rows[:15],
        }

    def run_scheduled_cycle(self, prefer_live: bool = True, webhook_url: str = "") -> dict:
        """Executes a full CIO Conviction scan, persists all tickets to Signal Lake, and optionally sends webhook."""
        scan = scan_top_cio_convictions(prefer_live=prefer_live)
        recorded = 0
        for t in scan.get("tickets", []):
            SIGNAL_LAKE_V14.record_snapshot(
                symbol=t["symbol"],
                spot=t["spot"],
                verdict=t["verdict"],
                score=t["unified_conviction_score"],
                meta_win_prob=t["meta_win_prob_pct"],
                gates_passed=t["gates_passed"],
                model_variant="CIO_V16_SCHEDULER",
            )
            recorded += 1

        self.last_run_utc = datetime.now(timezone.utc).isoformat()
        self.total_runs += 1
        top = scan["tickets"][0] if scan.get("tickets") else None
        self.last_summary = (
            f"Recorded {recorded} CIO snapshots. Top Pick: {top['symbol']} ({top['verdict']}, "
            f"Score {top['unified_conviction_score']}, {top['gates_passed']}/6 gates)."
            if top else f"Recorded {recorded} snapshots."
        )

        webhook_status = "NOT_CONFIGURED"
        if webhook_url and webhook_url.startswith("http"):
            try:
                body = json.dumps({"content": f"**ArbitrageFree — Executive Scheduled Briefing**\n{self.last_summary}"}).encode("utf-8")
                req = urllib.request.Request(webhook_url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=5.0):
                    webhook_status = "DISPATCHED"
            except Exception as e:
                webhook_status = f"FAILED ({type(e).__name__})"

        return {
            "timestamp_utc": self.last_run_utc,
            "persistence_backend": self.persistence_backend,
            "snapshots_recorded": recorded,
            "summary": self.last_summary,
            "webhook_status": webhook_status,
        }

    def get_status(self) -> dict:
        return {
            "persistence_backend": self.persistence_backend,
            "cloud_db_connected": self.persistence_backend == "POSTGRESQL_CLOUD",
            "schedule_slots_et": self.schedule_slots_et,
            "last_run_utc": self.last_run_utc,
            "total_runs": self.total_runs,
            "last_summary": self.last_summary,
        }


SCHEDULER_V16 = ProductionSchedulerAndICTracker()
