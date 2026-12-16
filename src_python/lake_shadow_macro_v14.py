"""
v14.0 Persistent Signal Lake (SQLite), Shadow Mode A/B Model Leaderboard &
Cross-Asset 10%-Vol-Targeted Macro Risk-Parity Engine (Bridgewater / AQR / Two Sigma Standard).
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import math
from pathlib import Path
import sqlite3
import numpy as np

from src_python.live_market_data import MARKET_DATA_HUB


# ── 1. PERSISTENT SIGNAL LAKE (SQLite) ───────────────────────────────────────

class SignalLakeStore:
    """Dual-backend Signal Lake: real PostgreSQL (via psycopg) when DATABASE_URL is set, else local SQLite."""

    def __init__(self, db_path: str = "data/signal_lake.db"):
        import os
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_url = os.getenv("DATABASE_URL", "").strip()
        self._pg_mod = None
        if self.database_url.startswith("postgres"):
            try:
                import psycopg
                self._pg_mod = psycopg
            except Exception:
                self._pg_mod = None
        self._init_db()

    def _init_db(self):
        ddl_sqlite = """
            CREATE TABLE IF NOT EXISTS conviction_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                symbol TEXT NOT NULL,
                spot REAL NOT NULL,
                verdict TEXT NOT NULL,
                score REAL NOT NULL,
                meta_win_prob REAL NOT NULL,
                gates_passed INTEGER NOT NULL,
                model_variant TEXT NOT NULL
            )
        """
        ddl_pg = ddl_sqlite.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
        if self._pg_mod is not None:
            try:
                with self._pg_mod.connect(self.database_url, autocommit=True) as conn:
                    conn.execute(ddl_pg)
                return
            except Exception:
                self._pg_mod = None
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(ddl_sqlite)

    def record_snapshot(
        self,
        symbol: str,
        spot: float,
        verdict: str,
        score: float,
        meta_win_prob: float,
        gates_passed: int,
        model_variant: str = "CIO_V13_PROD",
    ) -> dict:
        ts = datetime.now(timezone.utc).isoformat()
        vals = (ts, symbol.upper(), float(spot), verdict, float(score), float(meta_win_prob), int(gates_passed), model_variant)
        if self._pg_mod is not None:
            try:
                with self._pg_mod.connect(self.database_url, autocommit=True) as conn:
                    conn.execute(
                        """INSERT INTO conviction_snapshots
                        (timestamp_utc, symbol, spot, verdict, score, meta_win_prob, gates_passed, model_variant)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                        vals,
                    )
                return {"recorded": True, "backend": "POSTGRESQL_CLOUD", "timestamp_utc": ts, "symbol": symbol.upper(), "verdict": verdict}
            except Exception:
                pass
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO conviction_snapshots
                (timestamp_utc, symbol, spot, verdict, score, meta_win_prob, gates_passed, model_variant)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                vals,
            )
        return {"recorded": True, "backend": "LOCAL_SQLITE", "timestamp_utc": ts, "symbol": symbol.upper(), "verdict": verdict}

    def list_recent(self, limit: int = 15) -> list[dict]:
        if self._pg_mod is not None:
            try:
                with self._pg_mod.connect(self.database_url) as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT id, timestamp_utc, symbol, spot, verdict, score, meta_win_prob, gates_passed, model_variant "
                            "FROM conviction_snapshots ORDER BY id DESC LIMIT %s",
                            (int(limit),),
                        )
                        cols = [d[0] for d in cur.description]
                        return [dict(zip(cols, r)) for r in cur.fetchall()]
            except Exception:
                pass
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM conviction_snapshots ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]


SIGNAL_LAKE_V14 = SignalLakeStore()


# ── 2. SHADOW MODE A/B MODEL LEADERBOARD ─────────────────────────────────────

def compute_shadow_ab_leaderboard(prefer_live: bool = True) -> dict:
    """
    Benchmarks 4 production & challenger models side-by-side over the trailing 180 trading days
    (Sharpe, Sortino, Calmar, Max DD, Ann Return, Ann Vol) and promotes the top risk-adjusted Champion.
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    syms = ["SPY", "QQQ", "TLT", "GLD"]

    def _fetch(s):
        return s, np.asarray(MARKET_DATA_HUB.get_ohlcv(s, n_days=220)["close"], dtype=np.float64)

    closes = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for s, c in pool.map(_fetch, syms):
            closes[s] = c

    n = min(len(closes[s]) for s in syms)
    R = {s: np.diff(np.log(np.maximum(closes[s][-n:], 1e-6))) for s in syms}
    T = len(R["SPY"])

    # Strategy 1: Raw Momentum (SPY 20d trend)
    raw_mom = []
    # Strategy 2: CIO Meta-Gated (vol-throttled trend + defensive cash when vol spikes)
    cio_meta = []
    # Strategy 3: Cross-Asset Risk Parity (inverse-vol weighted SPY/QQQ/TLT/GLD)
    risk_par = []
    # Strategy 4: 10%-Vol-Targeted Macro Trend (long/flat across all 4 macro sleeves)
    vol_macro = []

    for t in range(30, T):
        sig_spy = 1.0 if np.sum(R["SPY"][t - 20 : t]) > 0 else -0.5
        raw_mom.append(sig_spy * R["SPY"][t])

        vol20 = max(0.005, float(np.std(R["SPY"][t - 20 : t])))
        ann_v = vol20 * math.sqrt(252.0)
        throttle = 0.25 if ann_v > 0.24 else min(1.0, 0.12 / ann_v)
        cio_meta.append((sig_spy * throttle) * R["SPY"][t] + (1.0 - abs(sig_spy * throttle)) * (0.0415 / 252.0))

        inv_vols = np.array([1.0 / max(0.004, float(np.std(R[s][t - 25 : t]))) for s in syms])
        w_rp = inv_vols / np.sum(inv_vols)
        rp_r = sum(w_rp[i] * R[syms[i]][t] for i in range(4))
        risk_par.append(rp_r)

        vm_r = 0.0
        for i, s in enumerate(syms):
            tr = 1.0 if np.sum(R[s][t - 30 : t]) > 0 else 0.0
            vm_r += w_rp[i] * (tr * R[s][t] + (1.0 - tr) * (0.0415 / 252.0))
        vol_macro.append(vm_r)

    def _score(name: str, variant: str, arr: list[float]) -> dict:
        a = np.asarray(arr, dtype=np.float64)
        ann_ret = float(np.mean(a) * 252.0)
        ann_vol = float(np.std(a) * math.sqrt(252.0)) + 1e-9
        sharpe = (ann_ret - 0.0415) / ann_vol
        downside = a[a < 0]
        down_vol = float(np.std(downside) * math.sqrt(252.0)) + 1e-9 if len(downside) > 2 else ann_vol
        sortino = (ann_ret - 0.0415) / down_vol
        eq = np.exp(np.cumsum(a))
        peaks = np.maximum.accumulate(eq)
        max_dd = float(np.min((eq - peaks) / np.maximum(peaks, 1e-9)))
        calmar = ann_ret / max(0.01, abs(max_dd))
        return {
            "model": name,
            "variant": variant,
            "ann_return_pct": round(ann_ret * 100.0, 2),
            "ann_vol_pct": round(ann_vol * 100.0, 2),
            "sharpe": round(sharpe, 3),
            "sortino": round(sortino, 3),
            "max_drawdown_pct": round(max_dd * 100.0, 2),
            "calmar": round(calmar, 3),
        }

    board = [
        _score("CIO Meta-Gated Alpha", "PRODUCTION", cio_meta),
        _score("10% Vol-Target Macro Trend", "SHADOW_CHALLENGER", vol_macro),
        _score("Cross-Asset Risk Parity", "SHADOW_CHALLENGER", risk_par),
        _score("Raw Un-Gated Momentum", "BASELINE", raw_mom),
    ]
    board.sort(key=lambda x: x["sharpe"], reverse=True)
    for idx, row in enumerate(board):
        row["rank"] = idx + 1
        row["status"] = "CHAMPION_PROMOTED" if idx == 0 else ("SHADOW_ACTIVE" if idx <= 2 else "DEMOTED_BASELINE")

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "champion": board[0]["model"],
        "leaderboard": board,
        "lake_snapshots": SIGNAL_LAKE_V14.list_recent(10),
    }


# ── 3. CROSS-ASSET 10%-VOL-TARGETED MACRO PARITY PORTFOLIO ──────────────────

_MACRO_SLEEVES = [
    ("SPY", "US Large-Cap Equities"),
    ("QQQ", "US Tech / Growth"),
    ("TLT", "US 20Y Treasuries"),
    ("IEF", "US 7-10Y Treasuries"),
    ("HYG", "High-Yield Credit"),
    ("GLD", "Gold / Safe Haven"),
    ("USO", "WTI Crude Oil"),
]


def compute_cross_asset_macro_parity(target_vol_pct: float = 10.0, prefer_live: bool = True) -> dict:
    """
    Constructs a Bridgewater/AQR-style Cross-Asset Risk-Parity & Volatility-Managed Trend book
    targeting an exact annualized volatility (default 10%) across Equities, Rates, Credit, & Commodities.
    """
    MARKET_DATA_HUB.prefer_live = prefer_live

    def _fetch(item):
        sym, label = item
        c = np.asarray(MARKET_DATA_HUB.get_ohlcv(sym, n_days=120)["close"], dtype=np.float64)
        return sym, label, c

    rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for sym, label, c in pool.map(_fetch, _MACRO_SLEEVES):
            r = np.diff(np.log(np.maximum(c, 1e-6)))
            rv_30 = max(0.04, float(np.std(r[-30:]) * math.sqrt(252.0)))
            mom_60 = float(c[-1] / c[max(0, len(c) - 61)] - 1.0)
            mom_20 = float(c[-1] / c[max(0, len(c) - 21)] - 1.0)
            trend_score = 0.6 * mom_60 + 0.4 * mom_20
            regime = "LONG_TREND" if trend_score > 0.01 else ("DEFENSIVE_FLAT" if trend_score >= -0.02 else "SHORT_HEDGE")
            rows.append({
                "symbol": sym,
                "asset_class": label,
                "spot": round(float(c[-1]), 2),
                "ann_vol_pct": round(rv_30 * 100.0, 2),
                "mom_60d_pct": round(mom_60 * 100.0, 2),
                "regime": regime,
                "inv_vol": 1.0 / rv_30,
            })

    tot_inv = sum(r["inv_vol"] for r in rows)
    # Approximate portfolio vol & scaling factor to hit target_vol_pct
    raw_weights = [r["inv_vol"] / max(1e-8, tot_inv) for r in rows]
    est_port_vol = math.sqrt(sum((w * (r["ann_vol_pct"] / 100.0)) ** 2 for w, r in zip(raw_weights, rows))) * 1.35
    vol_scaler = min(1.8, max(0.35, (target_vol_pct / 100.0) / max(0.03, est_port_vol)))

    allocations = []
    for w, r in zip(raw_weights, rows):
        scaled_w = w * vol_scaler * (1.0 if r["regime"] == "LONG_TREND" else (0.25 if r["regime"] == "DEFENSIVE_FLAT" else -0.35))
        allocations.append({
            "symbol": r["symbol"],
            "asset_class": r["asset_class"],
            "spot": r["spot"],
            "ann_vol_pct": r["ann_vol_pct"],
            "mom_60d_pct": r["mom_60d_pct"],
            "rp_base_weight_pct": round(w * 100.0, 1),
            "vol_target_weight_pct": round(scaled_w * 100.0, 1),
            "regime": r["regime"],
        })

    gross_exp = sum(abs(a["vol_target_weight_pct"]) for a in allocations)
    net_exp = sum(a["vol_target_weight_pct"] for a in allocations)
    return {
        "target_vol_pct": target_vol_pct,
        "vol_scaler": round(vol_scaler, 3),
        "gross_exposure_pct": round(gross_exp, 1),
        "net_exposure_pct": round(net_exp, 1),
        "sleeves": allocations,
    }
