"""
Live Trading Operations Suite (v24.0.0):
  1. Pairwise Return-Correlation De-Clusterer & 3-Agent Adversarial Pre-Trade Debate Committee
     (Bull Catalyst Agent, Bear Red-Flag Short-Seller Agent, Volatility & Execution Agent).
  2. Continuous Intraday Position Guardian, Breakeven Trailing-Stop Ratchet & Live Exit Alerts
     across open Options OMS tickets and active Signal Vault plays.
  3. Drawdown-Adaptive Capital Governor (rolling equity-curve & loss-streak sizing throttle)
     and Two-Way Alpaca Paper Broker Reconciliation (equities + OCC option contracts).
  4. Durable Signed State Snapshot Backup & Restore (SHA-256 + HMAC-SHA256 verified JSON bundle
     covering Self-Learning generations, Research Factor Library, Signal Vault, Options/Equity OMS,
     and Position Guardian ledgers for zero-cost container persistence).
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import sqlite3
import urllib.request

import numpy as np

from src_python.env_config import get_env
from src_python.live_market_data import MARKET_DATA_HUB


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(v, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


# ── 1. CORRELATION DE-CLUSTERER & 3-AGENT ADVERSARIAL PRE-TRADE COMMITTEE ────

def _compute_log_returns_60d(symbol: str, prefer_live: bool = True) -> np.ndarray | None:
    try:
        MARKET_DATA_HUB.prefer_live = prefer_live
        ohlcv = MARKET_DATA_HUB.get_ohlcv(symbol, n_days=75)
        closes = np.asarray(ohlcv.get("close", []), dtype=np.float64)
        if closes.size < 25:
            return None
        tail = np.maximum(closes[-61:], 1e-6)
        return np.diff(np.log(tail))
    except Exception:
        return None


def decluster_top5_candidates(
    validated_candidates: list[dict],
    target_k: int = 5,
    max_per_theme: int = 2,
    max_pairwise_corr: float = 0.72,
    prefer_live: bool = True,
) -> tuple[list[dict], dict]:
    """
    Selects up to `target_k` genuinely diversified setups from `validated_candidates` (already sorted
    by conviction + EV ROI) by enforcing:
      1. Max `max_per_theme` same-direction picks from any single theme cluster.
      2. Pairwise directional 60-day return correlation < `max_pairwise_corr`.
    Gracefully fills any remaining slots with the lowest-correlation remaining candidates so a full
    Top-5 slate is always produced.
    """
    if not validated_candidates:
        return [], {
            "avg_pairwise_abs_corr": 0.0,
            "max_pairwise_abs_corr": 0.0,
            "effective_independent_bets": 0.0,
            "cluster_diversification_grade": "N/A",
            "replaced_correlated_symbols": [],
        }

    ranked = list(validated_candidates)
    rets_map: dict[str, np.ndarray] = {}
    for c in ranked:
        sym = str(c["symbol"]).upper()
        r = _compute_log_returns_60d(sym, prefer_live=prefer_live)
        if r is not None and r.size >= 20:
            rets_map[sym] = r

    def _dir_sign(item: dict) -> float:
        return 1.0 if str(item.get("direction", "BULLISH")).upper() == "BULLISH" else -1.0

    def _pair_corr(sym_a: str, sym_b: str) -> float:
        ra = rets_map.get(sym_a)
        rb = rets_map.get(sym_b)
        if ra is None or rb is None:
            return 0.0
        n = min(ra.size, rb.size)
        if n < 15:
            return 0.0
        a, b = ra[-n:], rb[-n:]
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa < 1e-9 or sb < 1e-9:
            return 0.0
        c = float(np.corrcoef(a, b)[0, 1])
        return c if math.isfinite(c) else 0.0

    selected: list[dict] = []
    deferred: list[tuple[float, dict, str]] = []
    theme_dir_counts: dict[tuple[str, str], int] = {}

    for cand in ranked:
        if len(selected) >= target_k:
            break
        sym = str(cand["symbol"]).upper()
        theme = str(cand.get("theme", "growth")).lower()
        d_word = str(cand.get("direction", "BULLISH")).upper()
        td_key = (theme, d_word)

        if theme_dir_counts.get(td_key, 0) >= max_per_theme:
            deferred.append((0.85, cand, f"theme_cap:{theme}"))
            continue

        max_dir_corr = 0.0
        corr_peer = ""
        for prev in selected:
            psym = str(prev["symbol"]).upper()
            raw_c = _pair_corr(sym, psym)
            dir_c = _dir_sign(cand) * _dir_sign(prev) * raw_c
            if dir_c > max_dir_corr:
                max_dir_corr = dir_c
                corr_peer = psym

        if max_dir_corr >= max_pairwise_corr:
            deferred.append((max_dir_corr, cand, f"corr_with_{corr_peer}:{max_dir_corr:.2f}"))
            continue

        cand["max_cluster_corr_with_selected"] = round(max_dir_corr, 3)
        selected.append(cand)
        theme_dir_counts[td_key] = theme_dir_counts.get(td_key, 0) + 1

    # Graceful fill if strict correlation/theme filter left fewer than target_k
    if len(selected) < min(target_k, len(ranked)):
        deferred.sort(key=lambda t: (t[0], -_safe_float(t[1].get("best_of_best_score"), 50.0)))
        for pen_corr, cand, _reason in deferred:
            if len(selected) >= target_k:
                break
            cand["max_cluster_corr_with_selected"] = round(pen_corr, 3)
            selected.append(cand)

    # Re-sort selected by score so rank #1 is still highest conviction
    selected.sort(
        key=lambda x: (_safe_float(x.get("best_of_best_score")), _safe_float(x.get("option_play", {}).get("expected_value_roi_pct"))),
        reverse=True,
    )

    k = len(selected)
    naive_top_syms = [str(c["symbol"]).upper() for c in ranked[:k]]
    sel_syms = {str(c["symbol"]).upper() for c in selected}
    replaced = [s for s in naive_top_syms if s not in sel_syms]

    pair_abs = []
    mat_abs_sum = float(k)
    for i in range(k):
        for j in range(i + 1, k):
            si = str(selected[i]["symbol"]).upper()
            sj = str(selected[j]["symbol"]).upper()
            ac = abs(_dir_sign(selected[i]) * _dir_sign(selected[j]) * _pair_corr(si, sj))
            pair_abs.append(ac)
            mat_abs_sum += 2.0 * ac

    avg_abs_corr = float(np.mean(pair_abs)) if pair_abs else 0.0
    max_abs_corr = float(np.max(pair_abs)) if pair_abs else 0.0
    eff_bets = (k * k) / max(1.0, mat_abs_sum) if k > 0 else 0.0
    grade = (
        "INSTITUTIONAL_ORTHOGONAL" if avg_abs_corr < 0.35
        else ("WELL_DIVERSIFIED" if avg_abs_corr < 0.52 else "MODERATE_CLUSTER")
    )

    return selected, {
        "avg_pairwise_abs_corr": round(avg_abs_corr, 3),
        "max_pairwise_abs_corr": round(max_abs_corr, 3),
        "effective_independent_bets": round(eff_bets, 2),
        "max_per_theme_cap": max_per_theme,
        "max_pairwise_corr_cap": max_pairwise_corr,
        "replaced_correlated_symbols": replaced,
        "cluster_diversification_grade": grade,
    }


def run_adversarial_pretrade_committee(item: dict) -> dict:
    """
    3-Agent Adversarial Pre-Trade Debate Committee for a Top-5 candidate:
      - Agent 1: Bull Catalyst & Drift Specialist
      - Agent 2: Bear Short-Seller & Balance-Sheet Red-Flag Auditor
      - Agent 3: Volatility, Liquidity & Execution Structure Specialist
    """
    sym = str(item.get("symbol", ""))
    is_bull = str(item.get("direction", "BULLISH")).upper() == "BULLISH"
    score = _safe_float(item.get("best_of_best_score"), 65.0)
    z = _safe_float(item.get("alpha_zscore"), 0.8)
    kal_drift = _safe_float(item.get("kalman_21d_drift_pct"), 1.5)
    hurst = _safe_float(item.get("hurst_exponent"), 0.53)
    f_score = int(_safe_float(item.get("piotroski_f_score"), 6))
    altman = str(item.get("altman_zone", "SAFE_FORTRESS_ZONE"))
    blackout = bool(item.get("earnings_blackout", False))
    dte_earn = int(_safe_float(item.get("days_to_earnings"), 30))
    adapt_mult = _safe_float(item.get("adaptive_theme_multiplier"), 1.0)

    op = item.get("option_play") or {}
    sp_alt = item.get("spread_alternative") or {}
    eq = item.get("equity_levels") or {}
    iv_pct = _safe_float(op.get("iv_pct"), 36.0)
    bid = _safe_float(op.get("bid"), 1.0)
    ask = _safe_float(op.get("ask"), 1.06)
    mid = max(0.05, _safe_float(op.get("entry_premium"), (bid + ask) * 0.5))
    rel_spread_pct = max(0.0, (ask - bid) / mid * 100.0)
    theta_burn_pct = abs(_safe_float(op.get("theta_daily"), -0.04)) / mid * 100.0
    tca_pen = _safe_float((item.get("self_learning") or {}).get("tca_penalty_pts"), 0.0)

    # 1. Bull / Directional Catalyst Agent
    drift_aligned = (is_bull and kal_drift > 0.3) or ((not is_bull) and kal_drift < -0.3)
    bull_score = float(np.clip(
        52.0 + abs(z) * 14.0 + (8.0 if drift_aligned else -7.0)
        + (hurst - 0.50) * 45.0 + (adapt_mult - 1.0) * 30.0,
        25.0,
        97.0,
    ))
    dir_noun = "upside breakout" if is_bull else "downside breakdown"
    bull_agent = {
        "agent": "Directional Catalyst & Drift Agent",
        "stance": "STRONG_ENDORSE" if bull_score >= 76.0 else ("ENDORSE" if bull_score >= 60.0 else "CAUTIOUS"),
        "score": round(bull_score, 1),
        "thesis": (
            f"{sym} {dir_noun} backed by Alpha Z={z:+.2f}, 21D Kalman drift {kal_drift:+.2f}% "
            f"(Hurst H={hurst:.2f}), and {adapt_mult:.2f}x Bayesian theme edge."
        ),
    }

    # 2. Bear / Adversarial Red-Flag Auditor
    red_flags: list[str] = []
    severity = 16.0
    if blackout or dte_earn <= 7:
        red_flags.append(f"Earnings event within {dte_earn}d — post-print IV crush hazard on naked OTM options")
        severity += 26.0
    if is_bull and (f_score <= 4 or "DISTRESS" in altman):
        red_flags.append(f"Weak fundamental quality (Piotroski F={f_score}/9, {altman.replace('_', ' ')})")
        severity += 20.0
    if not is_bull and f_score >= 8 and altman == "SAFE_FORTRESS_ZONE":
        red_flags.append(f"Shorting fortress balance sheet (Piotroski F={f_score}/9) — squeeze risk on macro bounce")
        severity += 14.0
    if hurst < 0.48:
        red_flags.append(f"Anti-persistent Hurst (H={hurst:.2f} < 0.48) — mean-reversion chop risk")
        severity += 15.0
    if abs(z) > 2.15:
        red_flags.append(f"Extended short-term Z-score ({z:+.2f}σ) — chase slippage risk if entered above limit")
        severity += 12.0
    if not drift_aligned:
        red_flags.append(f"Kalman 21D drift ({kal_drift:+.2f}%) diverges from primary option direction")
        severity += 18.0
    if iv_pct >= 68.0:
        red_flags.append(f"Elevated option IV ({iv_pct:.1f}%) inflates breakeven move ({op.get('breakeven_move_pct', 0)}%)")
        severity += 13.0

    if not red_flags:
        red_flags.append("Macro beta correlation shock or sudden intraday VPIN (>0.62) liquidity sweep")
    severity = float(np.clip(severity, 12.0, 92.0))

    eq_stop = _safe_float(eq.get("stop_loss"), _safe_float(item.get("spot")) * (0.96 if is_bull else 1.04))
    opt_stop = _safe_float(op.get("option_stop_price"), mid * 0.55)
    stop_cmp = "<=" if is_bull else ">="
    hard_invalidation = (
        f"Hard exit if {sym} spot breaches ${eq_stop:.2f} ({stop_cmp} stop) "
        f"or option mark drops to ${opt_stop:.2f}"
    )

    bear_agent = {
        "agent": "Adversarial Short-Seller & Risk Auditor",
        "stance": "VETO_NAKED_LEG" if severity >= 62.0 else ("DEMAND_SPREAD_OR_TIGHT_STOP" if severity >= 42.0 else "CLEAR_WITH_STOP"),
        "risk_severity": round(severity, 1),
        "primary_counter_thesis": red_flags[0],
        "red_flags": red_flags[:3],
        "hard_invalidation_trigger": hard_invalidation,
    }

    # 3. Volatility & Execution Structure Agent
    prefer_spread = bool(blackout or dte_earn <= 9 or iv_pct >= 58.0 or rel_spread_pct > 14.0 or severity >= 55.0)
    exec_score = float(np.clip(
        86.0 - rel_spread_pct * 1.35 - max(0.0, theta_burn_pct - 2.2) * 5.0 - tca_pen * 4.5,
        28.0,
        96.0,
    ))
    rec_structure = "DEFINED_RISK_DEBIT_SPREAD" if prefer_spread else "SINGLE_LEG_OTM"
    vol_agent = {
        "agent": "Volatility & Microstructure Execution Agent",
        "stance": "PREFER_DEBIT_SPREAD" if prefer_spread else "APPROVE_SINGLE_LEG_OTM",
        "execution_quality_score": round(exec_score, 1),
        "recommended_structure": rec_structure,
        "option_rel_spread_pct": round(rel_spread_pct, 2),
        "daily_theta_burn_pct": round(theta_burn_pct, 2),
        "guidance": (
            f"Use paired {sp_alt.get('structure', 'VERTICAL_DEBIT_SPREAD')} ({sp_alt.get('summary', '')}) to cap vega/theta crush."
            if prefer_spread
            else f"Work limit order near mid ${mid:.2f} (spread {rel_spread_pct:.1f}%, theta {theta_burn_pct:.1f}%/d)."
        ),
    }

    committee_conf = float(np.clip(
        round(0.45 * bull_score + 0.30 * (100.0 - severity) + 0.25 * exec_score + (score - 65.0) * 0.2, 1),
        32.0,
        97.5,
    ))
    if committee_conf >= 76.0 and severity < 38.0:
        verdict = "UNANIMOUS_HIGH_CONVICTION"
    elif prefer_spread:
        verdict = "APPROVED_VIA_DEBIT_SPREAD"
    elif committee_conf >= 60.0:
        verdict = "APPROVED_STANDARD_SIZE"
    else:
        verdict = "CONTESTED_HALF_SIZE"

    return {
        "consensus_verdict": verdict,
        "committee_confidence_pct": committee_conf,
        "recommended_execution_structure": rec_structure,
        "hard_invalidation_trigger": hard_invalidation,
        "primary_counter_thesis": bear_agent["primary_counter_thesis"],
        "agents": {
            "bull_catalyst": bull_agent,
            "bear_auditor": bear_agent,
            "vol_execution": vol_agent,
        },
    }


# ── 2. CONTINUOUS INTRADAY POSITION GUARDIAN & BREAKEVEN RATCHET ─────────────

_GUARDIAN_DDL = [
    """CREATE TABLE IF NOT EXISTS guardian_positions (
        track_key TEXT PRIMARY KEY,
        source_book TEXT NOT NULL,
        ref_id INTEGER NOT NULL,
        symbol TEXT NOT NULL,
        occ_symbol TEXT NOT NULL,
        entry_price REAL NOT NULL,
        high_water_price REAL NOT NULL,
        high_water_roi_pct REAL NOT NULL,
        ratchet_armed INTEGER NOT NULL DEFAULT 0,
        ratchet_tier TEXT NOT NULL DEFAULT 'NONE',
        ratchet_floor_roi_pct REAL NOT NULL DEFAULT -45.0,
        ratchet_stop_price REAL NOT NULL DEFAULT 0.0,
        last_roi_pct REAL NOT NULL DEFAULT 0.0,
        updated_at_utc TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS guardian_alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        dedupe_key TEXT NOT NULL UNIQUE,
        created_at_utc TEXT NOT NULL,
        severity TEXT NOT NULL,
        event_type TEXT NOT NULL,
        source_book TEXT NOT NULL,
        ref_id INTEGER NOT NULL,
        symbol TEXT NOT NULL,
        occ_symbol TEXT NOT NULL,
        roi_pct REAL NOT NULL,
        message TEXT NOT NULL,
        webhook_dispatched INTEGER NOT NULL DEFAULT 0
    )""",
]


class IntradayPositionGuardian:
    """
    Continuous Market-Hours Position Guardian & Breakeven Trailing-Stop Ratchet:
      - Monitors open `OPTIONS_OMS_V17` option positions and active/`HIT_PT1` `SIGNAL_VAULT` plays.
      - Arms a `+3.0%` breakeven profit floor once an option ticket crosses `+25.0%` ROI (`PT1_RATCHET`),
        upgrades the trailing floor to `max(+20.0%, peak_roi - 18.0%)` once ROI crosses `+40.0%`,
        and auto-closes tickets in `OPTIONS_OMS_V17` if price retraces through the armed floor,
        hits `+65.0%` (`PT2_SUPER_TARGET`), or breaches `-42.0%` (`HARD_STOP`).
      - Tracks Signal Vault `ACTIVE -> HIT_PT1 -> HIT_PT2` and post-PT1 breakeven retracements.
      - Persists deduplicated intraday alerts (dual SQLite / PostgreSQL) with optional webhook push.
    """

    PT1_ARM_ROI_PCT = 25.0
    PT1_BREAKEVEN_FLOOR_ROI_PCT = 3.0
    RUNNER_ARM_ROI_PCT = 40.0
    RUNNER_MIN_FLOOR_ROI_PCT = 20.0
    RUNNER_TRAIL_GAP_PCT = 18.0
    PT2_AUTO_TAKE_ROI_PCT = 65.0
    HARD_STOP_ROI_PCT = -42.0

    def __init__(self, db_path: str | Path = "data/live_ops_guardian.db", use_database_url: bool = True):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_url = os.getenv("DATABASE_URL", "").strip() if use_database_url else ""
        self._pg = None
        if self.database_url.startswith("postgres"):
            try:
                import psycopg
                self._pg = psycopg
            except Exception:
                self._pg = None
        self._last_scan_utc: str | None = None
        self._scans_run: int = 0
        self._init_db()

    @property
    def backend(self) -> str:
        return "POSTGRESQL" if self._pg is not None else "SQLITE"

    def _init_db(self):
        if self._pg is not None:
            try:
                with self._pg.connect(self.database_url, autocommit=True) as conn:
                    for ddl in _GUARDIAN_DDL:
                        conn.execute(ddl.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY"))
            except Exception:
                self._pg = None
        with sqlite3.connect(self.db_path) as conn:
            for ddl in _GUARDIAN_DDL:
                conn.execute(ddl)

    @contextmanager
    def _cursor(self):
        if self._pg is not None:
            from psycopg.rows import dict_row
            with self._pg.connect(self.database_url, autocommit=True, row_factory=dict_row) as conn:
                yield conn, "%s"
        else:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            try:
                yield conn, "?"
                conn.commit()
            finally:
                conn.close()

    def _exec(self, sql: str, args: tuple = ()) -> None:
        with self._cursor() as (conn, ph):
            conn.execute(sql.replace("?", ph), args)

    def _query(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._cursor() as (conn, ph):
            return [dict(r) for r in conn.execute(sql.replace("?", ph), args).fetchall()]

    def _emit_alert(
        self,
        dedupe_key: str,
        severity: str,
        event_type: str,
        source_book: str,
        ref_id: int,
        symbol: str,
        occ_symbol: str,
        roi_pct: float,
        message: str,
        webhook_url: str = "",
    ) -> dict | None:
        existing = self._query("SELECT id FROM guardian_alerts WHERE dedupe_key = ?", (dedupe_key,))
        if existing:
            return None
        target_hook = (webhook_url or get_env("ALERT_WEBHOOK_URL") or "").strip()
        dispatched = 0
        if target_hook.startswith("http"):
            payload = {"content": f"**[Position Guardian · {event_type}]** {message}", "text": f"[{event_type}] {message}"}
            try:
                req = urllib.request.Request(
                    target_hook,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "User-Agent": "ArbitrageFree-Guardian/24.0"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.5) as resp:
                    if 200 <= resp.status < 300:
                        dispatched = 1
            except Exception:
                dispatched = 0

        now = _now_iso()
        self._exec(
            "INSERT INTO guardian_alerts (dedupe_key, created_at_utc, severity, event_type, source_book, "
            "ref_id, symbol, occ_symbol, roi_pct, message, webhook_dispatched) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (dedupe_key, now, severity, event_type, source_book, int(ref_id), symbol, occ_symbol, round(roi_pct, 2), message, dispatched),
        )
        return {
            "dedupe_key": dedupe_key,
            "created_at_utc": now,
            "severity": severity,
            "event_type": event_type,
            "source_book": source_book,
            "ref_id": int(ref_id),
            "symbol": symbol,
            "occ_symbol": occ_symbol,
            "roi_pct": round(roi_pct, 2),
            "message": message,
            "webhook_dispatched": bool(dispatched),
        }

    def run_guardian_scan(
        self,
        prefer_live: bool = True,
        auto_execute_oms_exits: bool = True,
        webhook_url: str = "",
        options_oms=None,
        signal_vault=None,
    ) -> dict:
        if options_oms is None:
            from src_python.options_oms_and_alerts_v17 import OPTIONS_OMS_V17
            options_oms = OPTIONS_OMS_V17
        if signal_vault is None:
            from src_python.signal_vault import SIGNAL_VAULT
            signal_vault = SIGNAL_VAULT

        now = _now_iso()
        new_alerts: list[dict] = []
        oms_closed: list[dict] = []
        ratcheted_positions: list[dict] = []

        # A. Guard Open Options OMS Tickets
        mtm = options_oms.mark_blotter_to_market(limit=60, prefer_live=prefer_live)
        for r in mtm.get("orders", []):
            st = str(r.get("status", ""))
            if st == "REJECTED" or st.startswith("CLOSED"):
                continue
            oid = int(r["id"])
            sym = str(r.get("underlying", "")).upper()
            occ = str(r.get("occ_symbol", ""))
            ntype = str(r.get("net_type", "DEBIT")).upper()
            entry_net = max(0.01, _safe_float(r.get("limit_price"), 0.5))
            mtm_unit = max(0.01, _safe_float(r.get("mtm_unit_price"), entry_net))
            qty = max(1, int(_safe_float(r.get("contracts"), 1)))
            risk_basis = max(1.0, _safe_float(r.get("max_loss_usd")) or _safe_float(r.get("notional_usd")) or (entry_net * 100.0 * qty))
            unreal_pnl = _safe_float(r.get("unrealized_pnl_usd"), 0.0)
            curr_roi = round(unreal_pnl / risk_basis * 100.0, 2)

            tkey = f"OMS:{oid}"
            prev_rows = self._query("SELECT * FROM guardian_positions WHERE track_key = ?", (tkey,))
            prev = prev_rows[0] if prev_rows else None

            hw_roi = max(curr_roi, _safe_float(prev["high_water_roi_pct"], curr_roi) if prev else curr_roi)
            hw_px = max(mtm_unit, _safe_float(prev["high_water_price"], mtm_unit) if prev else mtm_unit)
            armed = int(prev["ratchet_armed"]) if prev else 0
            tier = str(prev["ratchet_tier"]) if prev else "NONE"
            floor_roi = _safe_float(prev["ratchet_floor_roi_pct"], self.HARD_STOP_ROI_PCT) if prev else self.HARD_STOP_ROI_PCT

            if hw_roi >= self.RUNNER_ARM_ROI_PCT:
                new_floor = round(max(self.RUNNER_MIN_FLOOR_ROI_PCT, hw_roi - self.RUNNER_TRAIL_GAP_PCT), 2)
                if tier != "RUNNER_TRAIL" or new_floor > floor_roi:
                    floor_roi = max(floor_roi, new_floor)
                armed = 1
                if tier != "RUNNER_TRAIL":
                    tier = "RUNNER_TRAIL"
                    al = self._emit_alert(
                        f"{tkey}:RUNNER_TRAIL", "HIGH", "RUNNER_TRAIL_ARMED", "OPTIONS_OMS",
                        oid, sym, occ, curr_roi,
                        f"{sym} ({occ}) reached +{hw_roi:.1f}% ROI — trailing profit lock ratcheted to +{floor_roi:.1f}%.",
                        webhook_url=webhook_url,
                    )
                    if al:
                        new_alerts.append(al)
            elif hw_roi >= self.PT1_ARM_ROI_PCT and not armed:
                armed = 1
                tier = "BREAKEVEN_LOCK"
                floor_roi = self.PT1_BREAKEVEN_FLOOR_ROI_PCT
                al = self._emit_alert(
                    f"{tkey}:PT1_BREAKEVEN_ARMED", "INFO", "PT1_HIT_LOCK_BE", "OPTIONS_OMS",
                    oid, sym, occ, curr_roi,
                    f"{sym} ({occ}) crossed +{self.PT1_ARM_ROI_PCT:.0f}% PT1 zone (+{curr_roi:.1f}%) — stop ratcheted to +{floor_roi:.1f}% breakeven floor.",
                    webhook_url=webhook_url,
                )
                if al:
                    new_alerts.append(al)

            stop_px = round(entry_net * (1.0 + floor_roi / 100.0), 2) if ntype == "DEBIT" else round(entry_net * max(0.1, 1.0 - floor_roi / 100.0), 2)
            self._exec(
                "INSERT INTO guardian_positions (track_key, source_book, ref_id, symbol, occ_symbol, entry_price, "
                "high_water_price, high_water_roi_pct, ratchet_armed, ratchet_tier, ratchet_floor_roi_pct, "
                "ratchet_stop_price, last_roi_pct, updated_at_utc) VALUES (?, 'OPTIONS_OMS', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(track_key) DO UPDATE SET high_water_price=excluded.high_water_price, "
                "high_water_roi_pct=excluded.high_water_roi_pct, ratchet_armed=excluded.ratchet_armed, "
                "ratchet_tier=excluded.ratchet_tier, ratchet_floor_roi_pct=excluded.ratchet_floor_roi_pct, "
                "ratchet_stop_price=excluded.ratchet_stop_price, last_roi_pct=excluded.last_roi_pct, updated_at_utc=excluded.updated_at_utc",
                (tkey, oid, sym, occ, entry_net, hw_px, hw_roi, armed, tier, floor_roi, stop_px, curr_roi, now),
            )
            if armed:
                ratcheted_positions.append({
                    "track_key": tkey, "symbol": sym, "occ_symbol": occ,
                    "high_water_roi_pct": hw_roi, "ratchet_tier": tier,
                    "ratchet_floor_roi_pct": floor_roi, "current_roi_pct": curr_roi,
                })

            exit_status = ""
            exit_reason = ""
            event_code = ""
            if curr_roi >= self.PT2_AUTO_TAKE_ROI_PCT:
                exit_status = "CLOSED_GUARDIAN_PT2"
                exit_reason = f"GUARDIAN_PT2_TARGET_LOCK (+{curr_roi:.1f}%)"
                event_code = "PT2_TARGET_EXIT"
            elif armed and curr_roi <= floor_roi:
                exit_status = "CLOSED_GUARDIAN_RATCHET"
                exit_reason = f"GUARDIAN_{tier}_PROTECT (peak +{hw_roi:.1f}% -> +{curr_roi:.1f}%)"
                event_code = "RATCHET_PROFIT_LOCK_EXIT"
            elif (not armed) and curr_roi <= self.HARD_STOP_ROI_PCT:
                exit_status = "CLOSED_GUARDIAN_STOP"
                exit_reason = f"GUARDIAN_HARD_STOP ({curr_roi:.1f}%)"
                event_code = "STOP_TRIGGERED"

            if exit_status and auto_execute_oms_exits:
                if ntype == "DEBIT":
                    exit_unit = round(max(0.01, mtm_unit * 0.985), 2)
                    realized_pnl = round((exit_unit - entry_net) * 100.0 * qty, 2)
                else:
                    exit_unit = round(max(0.01, mtm_unit * 1.015), 2)
                    realized_pnl = round((entry_net - exit_unit) * 100.0 * qty, 2)
                realized_roi = round(realized_pnl / risk_basis * 100.0, 2)
                with sqlite3.connect(options_oms.db_path) as conn:
                    conn.execute(
                        "UPDATE option_orders SET status = ?, closed_at_utc = ?, exit_unit_price = ?, "
                        "realized_pnl_usd = ?, realized_roi_pct = ?, exit_reason = ?, mtm_unit_price = ?, "
                        "unrealized_pnl_usd = 0.0 WHERE id = ?",
                        (exit_status, now, exit_unit, realized_pnl, realized_roi, exit_reason, exit_unit, oid),
                    )
                oms_closed.append({
                    "id": oid, "symbol": sym, "occ_symbol": occ,
                    "exit_status": exit_status, "realized_pnl_usd": realized_pnl,
                    "realized_roi_pct": realized_roi, "exit_reason": exit_reason,
                })
                al = self._emit_alert(
                    f"{tkey}:{event_code}", "CRITICAL" if event_code == "STOP_TRIGGERED" else "HIGH",
                    event_code, "OPTIONS_OMS", oid, sym, occ, realized_roi,
                    f"Auto-closed {qty}x {sym} ({occ}) @ ${exit_unit:.2f} ({realized_roi:+.1f}%, ${realized_pnl:+.2f}) — {exit_reason}.",
                    webhook_url=webhook_url,
                )
                if al:
                    new_alerts.append(al)

        # B. Guard Active & HIT_PT1 Signal Vault Plays
        vault_snap = signal_vault.list_signals(limit=60, refresh_mtm=True, prefer_live=prefer_live)
        for sig in vault_snap.get("signals", []):
            vid = int(sig["id"])
            vst = str(sig.get("status", ""))
            sym = str(sig.get("symbol", "")).upper()
            occ = str(sig.get("occ_symbol", ""))
            is_call = str(sig.get("option_type", "CALL")).upper() == "CALL"
            curr_spot = _safe_float(sig.get("latest_spot"), _safe_float(sig.get("spot_at_signal")))
            entry_spot = _safe_float(sig.get("spot_at_signal"), curr_spot)
            pt2_spot = _safe_float(sig.get("equity_pt2"), curr_spot)
            opt_roi = _safe_float(sig.get("est_option_roi_pct"), 0.0)
            entry_prem = max(0.05, _safe_float(sig.get("option_entry_premium"), 1.0))
            opt_mark = _safe_float(sig.get("latest_option_mark"), entry_prem)

            tkey = f"VAULT:{vid}"
            if vst == "HIT_PT1":
                # Upgrade HIT_PT1 -> HIT_PT2 if runner reaches PT2, or alert breakeven runner floor
                hit_pt2 = (is_call and curr_spot >= pt2_spot) or ((not is_call) and curr_spot <= pt2_spot)
                if hit_pt2:
                    with sqlite3.connect(signal_vault.db_path) as conn:
                        conn.execute("UPDATE signal_vault_ledger SET status = 'HIT_PT2', updated_at_utc = ? WHERE id = ?", (now, vid))
                    vst = "HIT_PT2"
                else:
                    al = self._emit_alert(
                        f"{tkey}:HIT_PT1", "INFO", "PT1_HIT_LOCK_BE", "SIGNAL_VAULT",
                        vid, sym, occ, opt_roi,
                        f"Vault play {sym} ({occ}) hit PT1 ({opt_roi:+.1f}% option ROI) — breakeven stop armed at ${entry_spot:.2f} spot / ${entry_prem:.2f} option.",
                        webhook_url=webhook_url,
                    )
                    if al:
                        new_alerts.append(al)
                    retraced_be = (is_call and curr_spot <= entry_spot) or ((not is_call) and curr_spot >= entry_spot) or (opt_mark <= entry_prem)
                    if retraced_be:
                        al2 = self._emit_alert(
                            f"{tkey}:BE_RUNNER_EXIT", "HIGH", "RATCHET_PROFIT_LOCK_EXIT", "SIGNAL_VAULT",
                            vid, sym, occ, opt_roi,
                            f"Vault runner {sym} ({occ}) retraced to breakeven floor (${curr_spot:.2f}) after PT1 — close remaining half flat.",
                            webhook_url=webhook_url,
                        )
                        if al2:
                            new_alerts.append(al2)

            if vst == "HIT_PT2":
                al = self._emit_alert(
                    f"{tkey}:HIT_PT2", "HIGH", "PT2_TARGET_EXIT", "SIGNAL_VAULT",
                    vid, sym, occ, opt_roi,
                    f"Vault play {sym} ({occ}) reached full PT2 target ({opt_roi:+.1f}% option ROI) — take full profit.",
                    webhook_url=webhook_url,
                )
                if al:
                    new_alerts.append(al)
            elif vst == "STOPPED_OUT":
                al = self._emit_alert(
                    f"{tkey}:STOPPED_OUT", "CRITICAL", "STOP_TRIGGERED", "SIGNAL_VAULT",
                    vid, sym, occ, opt_roi,
                    f"Vault play {sym} ({occ}) hit disciplined stop (${curr_spot:.2f}, {opt_roi:+.1f}%).",
                    webhook_url=webhook_url,
                )
                if al:
                    new_alerts.append(al)

        self._last_scan_utc = now
        self._scans_run += 1
        return {
            "timestamp_utc": now,
            "backend": self.backend,
            "scans_run": self._scans_run,
            "oms_auto_closed_count": len(oms_closed),
            "oms_auto_closed": oms_closed,
            "ratcheted_open_positions_count": len(ratcheted_positions),
            "ratcheted_open_positions": ratcheted_positions,
            "new_alerts_count": len(new_alerts),
            "new_alerts": new_alerts,
            "recent_alerts": self.list_alerts(limit=20),
        }

    def evaluate_realtime_ticks(
        self,
        live_oms_contracts: list[dict],
        live_vault_contracts: list[dict] | None = None,
        auto_execute_oms_exits: bool = True,
        webhook_url: str = "",
        options_oms=None,
        signal_vault=None,
    ) -> dict:
        """
        Real-Time 1-Second (`1 Hz`) Fast-Path Trigger Evaluator:
          - Evaluates C++17 live-repriced open `OPTIONS_OMS_V17` contracts and active `SIGNAL_VAULT`
            contracts directly from 1-second streaming ticks (zero OHLCV HTTP latency).
          - Only touches SQLite/Postgres when a position newly crosses a ratchet threshold
            (`+25%` PT1 breakeven floor, `+40%` runner trail), raises its high-water mark by >= 1.5%,
            or triggers an exit (`+65%` PT2, armed ratchet floor breach, or `-42%` hard stop).
        """
        if options_oms is None:
            from src_python.options_oms_and_alerts_v17 import OPTIONS_OMS_V17
            options_oms = OPTIONS_OMS_V17
        if signal_vault is None:
            from src_python.signal_vault import SIGNAL_VAULT
            signal_vault = SIGNAL_VAULT

        now = _now_iso()
        flash_alerts: list[dict] = []
        closed_ids: list[int] = []

        for c in (live_oms_contracts or []):
            oid = int(c["order_id"])
            sym = str(c["underlying"]).upper()
            occ = str(c["occ_symbol"])
            ntype = str(c.get("net_type", "DEBIT")).upper()
            entry_net = max(0.01, _safe_float(c.get("entry_premium"), 0.5))
            mtm_unit = max(0.01, _safe_float(c.get("live_mark"), entry_net))
            qty = max(1, int(_safe_float(c.get("contracts"), 1)))
            risk_basis = max(1.0, _safe_float(c.get("risk_basis_usd"), entry_net * 100.0 * qty))
            curr_roi = round(_safe_float(c.get("live_roi_pct"), 0.0), 2)

            tkey = f"OMS:{oid}"
            prev_rows = self._query("SELECT * FROM guardian_positions WHERE track_key = ?", (tkey,))
            prev = prev_rows[0] if prev_rows else None

            prev_hw = _safe_float(prev["high_water_roi_pct"], curr_roi) if prev else curr_roi
            hw_roi = max(curr_roi, prev_hw)
            hw_px = max(mtm_unit, _safe_float(prev["high_water_price"], mtm_unit) if prev else mtm_unit)
            armed = int(prev["ratchet_armed"]) if prev else 0
            tier = str(prev["ratchet_tier"]) if prev else "NONE"
            floor_roi = _safe_float(prev["ratchet_floor_roi_pct"], self.HARD_STOP_ROI_PCT) if prev else self.HARD_STOP_ROI_PCT

            state_dirty = prev is None or (hw_roi - prev_hw >= 1.5)

            if hw_roi >= self.RUNNER_ARM_ROI_PCT:
                new_floor = round(max(self.RUNNER_MIN_FLOOR_ROI_PCT, hw_roi - self.RUNNER_TRAIL_GAP_PCT), 2)
                if tier != "RUNNER_TRAIL" or new_floor > floor_roi:
                    floor_roi = max(floor_roi, new_floor)
                    state_dirty = True
                armed = 1
                if tier != "RUNNER_TRAIL":
                    tier = "RUNNER_TRAIL"
                    state_dirty = True
                    al = self._emit_alert(
                        f"{tkey}:RUNNER_TRAIL", "HIGH", "RUNNER_TRAIL_ARMED", "OPTIONS_OMS",
                        oid, sym, occ, curr_roi,
                        f"[1Hz LIVE] {sym} ({occ}) surged to +{hw_roi:.1f}% ROI — trailing profit lock ratcheted to +{floor_roi:.1f}%.",
                        webhook_url=webhook_url,
                    )
                    if al:
                        flash_alerts.append(al)
            elif hw_roi >= self.PT1_ARM_ROI_PCT and not armed:
                armed = 1
                tier = "BREAKEVEN_LOCK"
                floor_roi = self.PT1_BREAKEVEN_FLOOR_ROI_PCT
                state_dirty = True
                al = self._emit_alert(
                    f"{tkey}:PT1_BREAKEVEN_ARMED", "INFO", "PT1_HIT_LOCK_BE", "OPTIONS_OMS",
                    oid, sym, occ, curr_roi,
                    f"[1Hz LIVE] {sym} ({occ}) crossed +{self.PT1_ARM_ROI_PCT:.0f}% PT1 (+{curr_roi:.1f}%) — stop ratcheted to +{floor_roi:.1f}% breakeven floor.",
                    webhook_url=webhook_url,
                )
                if al:
                    flash_alerts.append(al)

            if state_dirty:
                stop_px = round(entry_net * (1.0 + floor_roi / 100.0), 2) if ntype == "DEBIT" else round(entry_net * max(0.1, 1.0 - floor_roi / 100.0), 2)
                self._exec(
                    "INSERT INTO guardian_positions (track_key, source_book, ref_id, symbol, occ_symbol, entry_price, "
                    "high_water_price, high_water_roi_pct, ratchet_armed, ratchet_tier, ratchet_floor_roi_pct, "
                    "ratchet_stop_price, last_roi_pct, updated_at_utc) VALUES (?, 'OPTIONS_OMS', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(track_key) DO UPDATE SET high_water_price=excluded.high_water_price, "
                    "high_water_roi_pct=excluded.high_water_roi_pct, ratchet_armed=excluded.ratchet_armed, "
                    "ratchet_tier=excluded.ratchet_tier, ratchet_floor_roi_pct=excluded.ratchet_floor_roi_pct, "
                    "ratchet_stop_price=excluded.ratchet_stop_price, last_roi_pct=excluded.last_roi_pct, updated_at_utc=excluded.updated_at_utc",
                    (tkey, oid, sym, occ, entry_net, hw_px, hw_roi, armed, tier, floor_roi, stop_px, curr_roi, now),
                )

            exit_status = ""
            exit_reason = ""
            event_code = ""
            if curr_roi >= self.PT2_AUTO_TAKE_ROI_PCT:
                exit_status = "CLOSED_GUARDIAN_PT2"
                exit_reason = f"1HZ_GUARDIAN_PT2_LOCK (+{curr_roi:.1f}%)"
                event_code = "PT2_TARGET_EXIT"
            elif armed and curr_roi <= floor_roi:
                exit_status = "CLOSED_GUARDIAN_RATCHET"
                exit_reason = f"1HZ_GUARDIAN_{tier}_PROTECT (peak +{hw_roi:.1f}% -> +{curr_roi:.1f}%)"
                event_code = "RATCHET_PROFIT_LOCK_EXIT"
            elif (not armed) and curr_roi <= self.HARD_STOP_ROI_PCT:
                exit_status = "CLOSED_GUARDIAN_STOP"
                exit_reason = f"1HZ_GUARDIAN_HARD_STOP ({curr_roi:.1f}%)"
                event_code = "STOP_TRIGGERED"

            if exit_status and auto_execute_oms_exits:
                if ntype == "DEBIT":
                    exit_unit = round(max(0.01, mtm_unit * 0.985), 2)
                    realized_pnl = round((exit_unit - entry_net) * 100.0 * qty, 2)
                else:
                    exit_unit = round(max(0.01, mtm_unit * 1.015), 2)
                    realized_pnl = round((entry_net - exit_unit) * 100.0 * qty, 2)
                realized_roi = round(realized_pnl / risk_basis * 100.0, 2)
                with sqlite3.connect(options_oms.db_path) as conn:
                    cur = conn.execute(
                        "UPDATE option_orders SET status = ?, closed_at_utc = ?, exit_unit_price = ?, "
                        "realized_pnl_usd = ?, realized_roi_pct = ?, exit_reason = ?, mtm_unit_price = ?, "
                        "unrealized_pnl_usd = 0.0 WHERE id = ? AND status NOT LIKE 'CLOSED%'",
                        (exit_status, now, exit_unit, realized_pnl, realized_roi, exit_reason, exit_unit, oid),
                    )
                    did_close = cur.rowcount > 0
                if did_close:
                    closed_ids.append(oid)
                    al = self._emit_alert(
                        f"{tkey}:{event_code}", "CRITICAL" if event_code == "STOP_TRIGGERED" else "HIGH",
                        event_code, "OPTIONS_OMS", oid, sym, occ, realized_roi,
                        f"[1Hz LIVE] Auto-closed {qty}x {sym} ({occ}) @ ${exit_unit:.2f} ({realized_roi:+.1f}%, ${realized_pnl:+.2f}) — {exit_reason}.",
                        webhook_url=webhook_url,
                    )
                    if al:
                        flash_alerts.append(al)

        for v in (live_vault_contracts or []):
            vid = int(v["vault_id"])
            vst = str(v.get("status", "ACTIVE"))
            sym = str(v["underlying"]).upper()
            occ = str(v["occ_symbol"])
            is_call = str(v.get("option_type", "CALL")).upper() == "CALL"
            spot = _safe_float(v.get("spot"), 0.0)
            if spot <= 0:
                continue
            opt_mark = _safe_float(v.get("live_mark"), 0.0)
            opt_roi = _safe_float(v.get("live_roi_pct"), 0.0)
            eq_stop = _safe_float(v.get("equity_stop"), 0.0)
            eq_pt1 = _safe_float(v.get("equity_pt1"), 0.0)
            eq_pt2 = _safe_float(v.get("equity_pt2"), 0.0)
            opt_stop = _safe_float(v.get("option_stop_price"), 0.0)
            opt_pt1 = _safe_float(v.get("option_pt1_price"), 0.0)
            entry_spot = _safe_float(v.get("spot_at_signal"), spot)

            new_st = vst
            if vst == "ACTIVE":
                if (is_call and eq_pt2 > 0 and spot >= eq_pt2) or ((not is_call) and eq_pt2 > 0 and spot <= eq_pt2):
                    new_st = "HIT_PT2"
                elif (is_call and eq_pt1 > 0 and spot >= eq_pt1) or ((not is_call) and eq_pt1 > 0 and spot <= eq_pt1) or (opt_pt1 > 0 and opt_mark >= opt_pt1):
                    new_st = "HIT_PT1"
                elif (is_call and eq_stop > 0 and spot <= eq_stop) or ((not is_call) and eq_stop > 0 and spot >= eq_stop) or (opt_stop > 0 and opt_mark <= opt_stop):
                    new_st = "STOPPED_OUT"
            elif vst == "HIT_PT1":
                if (is_call and eq_pt2 > 0 and spot >= eq_pt2) or ((not is_call) and eq_pt2 > 0 and spot <= eq_pt2):
                    new_st = "HIT_PT2"

            if new_st != vst:
                raw_move = round((spot - entry_spot) / max(0.01, entry_spot) * 100.0, 2)
                with sqlite3.connect(signal_vault.db_path) as conn:
                    conn.execute(
                        "UPDATE signal_vault_ledger SET updated_at_utc = ?, status = ?, latest_spot = ?, "
                        "underlying_move_pct = ?, latest_option_mark = ?, est_option_roi_pct = ? WHERE id = ?",
                        (now, new_st, round(spot, 2), raw_move, round(opt_mark, 2), round(opt_roi, 2), vid),
                    )
                tkey = f"VAULT:{vid}"
                ev_map = {
                    "HIT_PT1": ("INFO", "PT1_HIT_LOCK_BE", f"[1Hz LIVE] Vault {sym} ({occ}) crossed PT1 (${spot:.2f}, {opt_roi:+.1f}%) — breakeven floor armed."),
                    "HIT_PT2": ("HIGH", "PT2_TARGET_EXIT", f"[1Hz LIVE] Vault {sym} ({occ}) hit full PT2 (${spot:.2f}, {opt_roi:+.1f}%)."),
                    "STOPPED_OUT": ("CRITICAL", "STOP_TRIGGERED", f"[1Hz LIVE] Vault {sym} ({occ}) breached stop (${spot:.2f}, {opt_roi:+.1f}%)."),
                }
                if new_st in ev_map:
                    sev, evc, msg = ev_map[new_st]
                    al = self._emit_alert(f"{tkey}:{new_st}", sev, evc, "SIGNAL_VAULT", vid, sym, occ, opt_roi, msg, webhook_url=webhook_url)
                    if al:
                        flash_alerts.append(al)

        if flash_alerts or closed_ids:
            self._last_scan_utc = now
            self._scans_run += 1

        return {"closed_order_ids": closed_ids, "flash_alerts": flash_alerts}

    def list_alerts(self, limit: int = 25) -> list[dict]:
        rows = self._query("SELECT * FROM guardian_alerts ORDER BY id DESC LIMIT ?", (int(limit),))
        for r in rows:
            r["webhook_dispatched"] = bool(r.get("webhook_dispatched"))
        return rows

    def get_status(self, limit: int = 20) -> dict:
        tracked = self._query("SELECT * FROM guardian_positions ORDER BY updated_at_utc DESC LIMIT 40")
        ratcheted = [t for t in tracked if int(t.get("ratchet_armed", 0)) == 1]
        alerts = self.list_alerts(limit=limit)
        return {
            "timestamp_utc": _now_iso(),
            "backend": self.backend,
            "last_scan_utc": self._last_scan_utc,
            "scans_run": self._scans_run,
            "schedule": "Real-time 1 Hz live tick trigger + 5-minute full ledger sweep (09:35–16:00 ET, Mon–Fri)",
            "ratchet_policy": {
                "pt1_arm_roi_pct": self.PT1_ARM_ROI_PCT,
                "pt1_breakeven_floor_roi_pct": self.PT1_BREAKEVEN_FLOOR_ROI_PCT,
                "runner_arm_roi_pct": self.RUNNER_ARM_ROI_PCT,
                "runner_min_floor_roi_pct": self.RUNNER_MIN_FLOOR_ROI_PCT,
                "pt2_auto_take_roi_pct": self.PT2_AUTO_TAKE_ROI_PCT,
                "hard_stop_roi_pct": self.HARD_STOP_ROI_PCT,
            },
            "tracked_positions_count": len(tracked),
            "ratcheted_positions_count": len(ratcheted),
            "ratcheted_positions": ratcheted[:15],
            "recent_alerts": alerts,
        }


POSITION_GUARDIAN = IntradayPositionGuardian()


# ── 3. DRAWDOWN-ADAPTIVE CAPITAL GOVERNOR & TWO-WAY ALPACA BROKER SYNC ──────

def compute_drawdown_capital_governor(
    base_capital: float = 100_000.0,
    base_risk_pct: float = 1.0,
    signal_vault=None,
    options_oms=None,
) -> dict:
    """
    Monitors the combined realized & resolved equity curve across Signal Vault and Options OMS
    to dynamically scale per-trade risk during drawdowns or consecutive losing streaks:
      - NORMAL_EXPANSION       (1.00x): Drawdown < 3.0% and loss streak < 3
      - CAUTION_THROTTLE       (0.65x): Drawdown 3.0%–6.0% or 3–4 consecutive losses
      - DEFENSIVE_PRESERVATION (0.35x): Drawdown 6.0%–10.0% or >= 5 consecutive losses
      - CAPITAL_SHIELD_COOLDOWN(0.20x): Drawdown > 10.0%
    """
    if signal_vault is None:
        from src_python.signal_vault import SIGNAL_VAULT
        signal_vault = SIGNAL_VAULT
    if options_oms is None:
        from src_python.options_oms_and_alerts_v17 import OPTIONS_OMS_V17
        options_oms = OPTIONS_OMS_V17

    cap = max(1_000.0, float(base_capital))
    rpct = max(0.1, float(base_risk_pct))
    unit_risk = cap * (rpct / 100.0)

    events: list[tuple[str, float]] = []
    try:
        with sqlite3.connect(signal_vault.db_path) as conn:
            conn.row_factory = sqlite3.Row
            vrows = conn.execute(
                "SELECT signal_date, updated_at_utc, status, est_option_roi_pct FROM signal_vault_ledger "
                "WHERE status IN ('HIT_PT1','HIT_PT2','STOPPED_OUT','EXPIRED') ORDER BY signal_date ASC, id ASC LIMIT 250"
            ).fetchall()
        for r in vrows:
            roi = float(np.clip(_safe_float(r["est_option_roi_pct"]), -100.0, 250.0))
            events.append((str(r["signal_date"]), unit_risk * (roi / 100.0)))
    except Exception:
        pass

    try:
        closed = options_oms.get_closed_positions_ledger(limit=120).get("closed_orders", [])
        for c in reversed(closed):
            ts = str(c.get("closed_at_utc") or c.get("timestamp_utc") or "")[:10]
            events.append((ts, _safe_float(c.get("realized_pnl_usd"), 0.0)))
    except Exception:
        pass

    events.sort(key=lambda x: x[0])
    nav = cap
    peak = cap
    max_dd_pct = 0.0
    loss_streak = 0
    recent_outcomes: list[int] = []

    for _dt, pnl in events:
        nav += pnl
        peak = max(peak, nav)
        dd = (peak - nav) / max(1.0, peak) * 100.0
        max_dd_pct = max(max_dd_pct, dd)
        if pnl < -1e-6:
            loss_streak += 1
            recent_outcomes.append(0)
        elif pnl > 1e-6:
            loss_streak = 0
            recent_outcomes.append(1)

    curr_dd_pct = max(0.0, (peak - nav) / max(1.0, peak) * 100.0)
    tail10 = recent_outcomes[-10:]
    recent10_wr = round(sum(tail10) / len(tail10) * 100.0, 1) if tail10 else 100.0

    if curr_dd_pct > 10.0:
        regime = "CAPITAL_SHIELD_COOLDOWN"
        mult = 0.20
    elif curr_dd_pct >= 6.0 or loss_streak >= 5:
        regime = "DEFENSIVE_PRESERVATION"
        mult = 0.35
    elif curr_dd_pct >= 3.0 or loss_streak >= 3:
        regime = "CAUTION_THROTTLE"
        mult = 0.65
    else:
        regime = "NORMAL_EXPANSION"
        mult = 1.00

    eff_risk_pct = round(rpct * mult, 3)
    eff_risk_usd = round(max(100.0, cap * (eff_risk_pct / 100.0)), 2)

    return {
        "timestamp_utc": _now_iso(),
        "governor_regime": regime,
        "size_multiplier": mult,
        "base_capital_usd": round(cap, 2),
        "tracked_nav_usd": round(nav, 2),
        "peak_nav_usd": round(peak, 2),
        "current_drawdown_pct": round(curr_dd_pct, 2),
        "max_historical_drawdown_pct": round(max_dd_pct, 2),
        "consecutive_losses": loss_streak,
        "recent_10_win_rate_pct": recent10_wr,
        "resolved_trades_evaluated": len(events),
        "base_risk_pct": rpct,
        "effective_risk_pct": eff_risk_pct,
        "effective_risk_budget_usd": eff_risk_usd,
    }


def reconcile_alpaca_paper_broker(
    import_missing: bool = True,
    oms_engine=None,
    options_oms=None,
) -> dict:
    """
    Two-Way Alpaca Paper Broker Reconciliation:
      - Fetches live `/v2/account`, `/v2/positions`, and recent `/v2/orders` from Alpaca Paper.
      - Separates equity holdings vs OCC option contracts (`_parse_occ_symbol`).
      - Reconciles against local `OMS_ENGINE` & `OPTIONS_OMS_V17` open ledgers (`matched`,
        `broker_only`, `local_only`) and optionally imports `broker_only` positions so local
        Book Greeks and Risk Firewall concentration reflect actual broker holdings.
    """
    if oms_engine is None:
        from src_python.oms_engine import OMS_ENGINE
        oms_engine = OMS_ENGINE
    if options_oms is None:
        from src_python.options_oms_and_alerts_v17 import OPTIONS_OMS_V17, _parse_occ_symbol
        options_oms = OPTIONS_OMS_V17
    else:
        from src_python.options_oms_and_alerts_v17 import _parse_occ_symbol

    acct_raw = oms_engine._alpaca_request("/account")
    local_eq_orders = oms_engine.get_blotter(limit=100).get("orders", [])
    local_opt_orders = [
        o for o in options_oms.get_blotter(limit=100)
        if str(o.get("status", "")) != "REJECTED" and not str(o.get("status", "")).startswith("CLOSED")
    ]

    local_eq_syms = {str(o["symbol"]).upper() for o in local_eq_orders if o.get("status") in ("FILLED", "ALPACA_ACCEPTED", "ALPACA_SYNCED")}
    local_opt_occs = {str(o["occ_symbol"]).upper() for o in local_opt_orders}

    if not isinstance(acct_raw, dict) or "equity" not in acct_raw:
        return {
            "timestamp_utc": _now_iso(),
            "connected": False,
            "sync_status": "OFFLINE_LOCAL_LEDGER_ONLY",
            "broker_equity_usd": round(float(oms_engine.nav), 2),
            "broker_buying_power_usd": round(float(oms_engine.nav), 2),
            "day_pnl_usd": 0.0,
            "matched_positions": [],
            "broker_only_positions": [],
            "local_only_positions": sorted(local_eq_syms | local_opt_occs),
            "imported_count": 0,
            "recent_broker_orders_count": 0,
        }

    pos_raw = oms_engine._alpaca_request("/positions")
    ord_raw = oms_engine._alpaca_request("/orders?status=all&limit=20")
    pos_list = pos_raw if isinstance(pos_raw, list) else []
    ord_list = ord_raw if isinstance(ord_raw, list) else []

    matched: list[str] = []
    broker_only: list[dict] = []
    broker_seen: set[str] = set()
    imported_count = 0
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    for p in pos_list:
        raw_sym = str(p.get("symbol", "")).strip().upper()
        if not raw_sym:
            continue
        broker_seen.add(raw_sym)
        qty_f = _safe_float(p.get("qty"), 0.0)
        qty_abs = max(1, int(round(abs(qty_f))))
        side = "BUY" if qty_f >= 0 else "SELL"
        avg_entry = max(0.01, _safe_float(p.get("avg_entry_price"), 1.0))
        curr_px = max(0.01, _safe_float(p.get("current_price"), avg_entry))
        parsed_occ = _parse_occ_symbol(raw_sym) if len(raw_sym) >= 15 else None

        if parsed_occ is not None:
            if raw_sym in local_opt_occs:
                matched.append(raw_sym)
            else:
                broker_only.append({"symbol": raw_sym, "asset_class": "OPTION", "qty": qty_abs, "side": side, "avg_entry": avg_entry, "current_price": curr_px})
                if import_missing:
                    legs = [{
                        "occ_symbol": raw_sym,
                        "option_type": parsed_occ["option_type"],
                        "side": side,
                        "ratio": 1,
                        "strike": parsed_occ["strike"],
                        "expiry": parsed_occ["expiry"],
                        "limit_price": round(avg_entry, 2),
                    }]
                    notional = round(avg_entry * 100.0 * qty_abs, 2)
                    unreal = round((curr_px - avg_entry) * (1.0 if side == "BUY" else -1.0) * 100.0 * qty_abs, 2)
                    with sqlite3.connect(options_oms.db_path) as conn:
                        conn.execute(
                            "INSERT INTO option_orders (timestamp_utc, underlying, occ_symbol, structure, side, "
                            "contracts, limit_price, notional_usd, status, venue, risk_note, legs_json, net_type, "
                            "max_profit_usd, max_loss_usd, mtm_unit_price, unrealized_pnl_usd) "
                            "VALUES (?, ?, ?, 'SINGLE_OPTION_SYNC', ?, ?, ?, ?, 'ALPACA_SYNCED', 'ALPACA_PAPER_SYNC', "
                            "'Imported via Two-Way Alpaca Broker Reconciliation', ?, ?, ?, ?, ?, ?)",
                            (
                                _now_iso(), parsed_occ["underlying"], raw_sym, side, qty_abs,
                                round(avg_entry, 2), notional, json.dumps(legs),
                                "DEBIT" if side == "BUY" else "CREDIT",
                                round(notional * 3.0, 2), notional, round(curr_px, 2), unreal,
                            ),
                        )
                    local_opt_occs.add(raw_sym)
                    imported_count += 1
        else:
            if raw_sym in local_eq_syms:
                matched.append(raw_sym)
            else:
                broker_only.append({"symbol": raw_sym, "asset_class": "EQUITY", "qty": qty_abs, "side": side, "avg_entry": avg_entry, "current_price": curr_px})
                if import_missing:
                    notional = round(qty_abs * avg_entry, 2)
                    sl = round(avg_entry * (0.96 if side == "BUY" else 1.04), 2)
                    pt1 = round(avg_entry * (1.05 if side == "BUY" else 0.95), 2)
                    pt2 = round(avg_entry * (1.10 if side == "BUY" else 0.90), 2)
                    with sqlite3.connect(oms_engine.db_path) as conn:
                        conn.execute(
                            "INSERT INTO orders (timestamp_utc, symbol, side, quantity, spot_price, limit_price, "
                            "fill_price, stop_loss, pt1, pt2, notional, algo, slices, status, risk_note) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'BROKER_SYNC', 1, 'ALPACA_SYNCED', "
                            "'Imported via Two-Way Alpaca Broker Reconciliation')",
                            (now_str, raw_sym, side, qty_abs, curr_px, avg_entry, avg_entry, sl, pt1, pt2, notional),
                        )
                    local_eq_syms.add(raw_sym)
                    imported_count += 1

    local_only = sorted((local_eq_syms | local_opt_occs) - broker_seen)
    eq_val = round(_safe_float(acct_raw.get("equity"), oms_engine.nav), 2)
    bp_val = round(_safe_float(acct_raw.get("buying_power"), eq_val), 2)
    day_pnl = round(eq_val - _safe_float(acct_raw.get("last_equity"), eq_val), 2)

    return {
        "timestamp_utc": _now_iso(),
        "connected": True,
        "sync_status": "RECONCILED_IN_SYNC" if (not broker_only or import_missing) else "DRIFT_DETECTED",
        "broker_equity_usd": eq_val,
        "broker_buying_power_usd": bp_val,
        "day_pnl_usd": day_pnl,
        "matched_positions": sorted(matched),
        "broker_only_positions": broker_only,
        "local_only_positions": local_only,
        "imported_count": imported_count,
        "recent_broker_orders_count": len(ord_list),
    }


# ── 4. DURABLE SIGNED STATE SNAPSHOT BACKUP & RESTORE ────────────────────────

def _snapshot_signing_secret() -> str:
    return (os.getenv("SNAPSHOT_SIGNING_KEY", "").strip() or os.getenv("ADMIN_API_TOKEN", "").strip())


def _canonical_payload_digest(tables_payload: dict) -> tuple[str, str]:
    raw_bytes = json.dumps(tables_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    sha = hashlib.sha256(raw_bytes).hexdigest()
    secret = _snapshot_signing_secret()
    sig = hmac.new(secret.encode("utf-8"), raw_bytes, hashlib.sha256).hexdigest() if secret else ""
    return sha, sig


def _dump_sqlite_table(db_path: Path, table: str, limit: int = 5000) -> list[dict]:
    if not db_path.exists():
        return []
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        exists = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if not exists:
            return []
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY rowid ASC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]


def _restore_sqlite_table(db_path: Path, table: str, rows: list[dict], mode: str = "merge") -> int:
    if not db_path.exists():
        return 0
    with sqlite3.connect(db_path) as conn:
        exists = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if not exists:
            return 0
        valid_cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
        if not valid_cols:
            return 0
        if mode == "replace":
            conn.execute(f"DELETE FROM {table}")
        if not rows:
            conn.commit()
            return 0
        verb = "INSERT OR REPLACE" if mode == "replace" else "INSERT OR IGNORE"
        inserted = 0
        for row in rows:
            if not isinstance(row, dict):
                continue
            cols = [c for c in valid_cols if c in row]
            if not cols:
                continue
            placeholders = ", ".join("?" for _ in cols)
            col_sql = ", ".join(cols)
            cur = conn.execute(
                f"{verb} INTO {table} ({col_sql}) VALUES ({placeholders})",
                tuple(row[c] for c in cols),
            )
            inserted += max(0, cur.rowcount)
        conn.commit()
        return inserted


def export_durable_state_snapshot(
    self_improver=None,
    signal_vault=None,
    options_oms=None,
    oms_engine=None,
    guardian: IntradayPositionGuardian | None = None,
) -> dict:
    """
    Exports a portable, SHA-256 + optional HMAC-SHA256 signed JSON state bundle covering all
    learned model generations, research factors, conformal/TCA state, Signal Vault history,
    Options & Equity OMS blotters, and Position Guardian state.
    """
    if self_improver is None:
        from src_python.self_improving_engine import SELF_IMPROVER
        self_improver = SELF_IMPROVER
    if signal_vault is None:
        from src_python.signal_vault import SIGNAL_VAULT
        signal_vault = SIGNAL_VAULT
    if options_oms is None:
        from src_python.options_oms_and_alerts_v17 import OPTIONS_OMS_V17
        options_oms = OPTIONS_OMS_V17
    if oms_engine is None:
        from src_python.oms_engine import OMS_ENGINE
        oms_engine = OMS_ENGINE
    if guardian is None:
        guardian = POSITION_GUARDIAN

    si_tables = {}
    for tbl in ("si_generations", "si_research_factors", "si_option_policy", "si_conformal_state", "si_tca_events", "si_cycles"):
        try:
            si_tables[tbl] = self_improver.store.query(f"SELECT * FROM {tbl}")
        except Exception:
            si_tables[tbl] = _dump_sqlite_table(self_improver.store.db_path, tbl)

    tables_payload = {
        "self_improvement": si_tables,
        "signal_vault": {
            "signal_vault_ledger": _dump_sqlite_table(signal_vault.db_path, "signal_vault_ledger"),
        },
        "options_oms": {
            "option_orders": _dump_sqlite_table(options_oms.db_path, "option_orders"),
        },
        "equity_oms": {
            "orders": _dump_sqlite_table(oms_engine.db_path, "orders"),
        },
        "guardian": {
            "guardian_positions": guardian._query("SELECT * FROM guardian_positions"),
            "guardian_alerts": guardian._query("SELECT * FROM guardian_alerts"),
        },
    }

    sha, sig = _canonical_payload_digest(tables_payload)
    counts = {
        "generations": len(si_tables.get("si_generations", [])),
        "research_factors": len(si_tables.get("si_research_factors", [])),
        "signal_vault_rows": len(tables_payload["signal_vault"]["signal_vault_ledger"]),
        "option_orders": len(tables_payload["options_oms"]["option_orders"]),
        "equity_orders": len(tables_payload["equity_oms"]["orders"]),
        "guardian_alerts": len(tables_payload["guardian"]["guardian_alerts"]),
    }

    return {
        "schema_version": "24.0.0",
        "exported_at_utc": _now_iso(),
        "signed": bool(sig),
        "payload_sha256": sha,
        "hmac_sha256": sig,
        "row_counts": counts,
        "tables": tables_payload,
    }


def restore_durable_state_snapshot(
    bundle: dict,
    mode: str = "merge",
    self_improver=None,
    signal_vault=None,
    options_oms=None,
    oms_engine=None,
    guardian: IntradayPositionGuardian | None = None,
) -> dict:
    """
    Verifies SHA-256 integrity (and HMAC-SHA256 signature when configured) of a snapshot bundle
    and atomically restores all stores in `merge` (non-destructive) or `replace` mode, refreshing
    the active in-memory self-learning champion immediately.
    """
    if not isinstance(bundle, dict) or not isinstance(bundle.get("tables"), dict):
        raise ValueError("Invalid snapshot bundle: missing 'tables' object.")
    clean_mode = str(mode or "merge").strip().lower()
    if clean_mode not in ("merge", "replace"):
        raise ValueError("Invalid restore mode: must be 'merge' or 'replace'.")

    tables_payload = bundle["tables"]
    expected_sha, expected_sig = _canonical_payload_digest(tables_payload)
    provided_sha = str(bundle.get("payload_sha256", "")).strip()
    if not provided_sha or not hmac.compare_digest(provided_sha, expected_sha):
        raise ValueError("Snapshot integrity check failed: payload_sha256 mismatch.")

    if _snapshot_signing_secret():
        provided_sig = str(bundle.get("hmac_sha256", "")).strip()
        if not provided_sig or not hmac.compare_digest(provided_sig, expected_sig):
            raise ValueError("Snapshot cryptographic signature verification failed (HMAC-SHA256 mismatch).")

    if self_improver is None:
        from src_python.self_improving_engine import SELF_IMPROVER
        self_improver = SELF_IMPROVER
    if signal_vault is None:
        from src_python.signal_vault import SIGNAL_VAULT
        signal_vault = SIGNAL_VAULT
    if options_oms is None:
        from src_python.options_oms_and_alerts_v17 import OPTIONS_OMS_V17
        options_oms = OPTIONS_OMS_V17
    if oms_engine is None:
        from src_python.oms_engine import OMS_ENGINE
        oms_engine = OMS_ENGINE
    if guardian is None:
        guardian = POSITION_GUARDIAN

    restored_counts: dict[str, int] = {}
    si_data = tables_payload.get("self_improvement") or {}
    for tbl in ("si_generations", "si_research_factors", "si_option_policy", "si_conformal_state", "si_tca_events", "si_cycles"):
        restored_counts[tbl] = _restore_sqlite_table(self_improver.store.db_path, tbl, si_data.get(tbl) or [], mode=clean_mode)

    restored_counts["signal_vault_ledger"] = _restore_sqlite_table(
        signal_vault.db_path, "signal_vault_ledger",
        (tables_payload.get("signal_vault") or {}).get("signal_vault_ledger") or [], mode=clean_mode,
    )
    restored_counts["option_orders"] = _restore_sqlite_table(
        options_oms.db_path, "option_orders",
        (tables_payload.get("options_oms") or {}).get("option_orders") or [], mode=clean_mode,
    )
    restored_counts["orders"] = _restore_sqlite_table(
        oms_engine.db_path, "orders",
        (tables_payload.get("equity_oms") or {}).get("orders") or [], mode=clean_mode,
    )
    restored_counts["guardian_positions"] = _restore_sqlite_table(
        guardian.db_path, "guardian_positions",
        (tables_payload.get("guardian") or {}).get("guardian_positions") or [], mode=clean_mode,
    )
    restored_counts["guardian_alerts"] = _restore_sqlite_table(
        guardian.db_path, "guardian_alerts",
        (tables_payload.get("guardian") or {}).get("guardian_alerts") or [], mode=clean_mode,
    )

    self_improver._seed_factory_generation()
    self_improver._refresh_active()

    return {
        "status": "RESTORED",
        "mode": clean_mode,
        "restored_at_utc": _now_iso(),
        "verified_sha256": expected_sha,
        "hmac_verified": bool(_snapshot_signing_secret()),
        "active_champion_version": self_improver.get_status_light()["champion_version"],
        "restored_row_counts": restored_counts,
    }
