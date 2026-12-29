"""
Autonomous Self-Improving Quant Engine — "Self-Learning AI Lab".

Runs a daily post-close Evolution Cycle (16:20 ET) plus on-demand cycles that:

  1. Online Factor-Weight Learner — Multiplicative-Weights (Hedge) + Ridge cross-sectional IC
     meta-learner over Momentum / Mean-Reversion / Volatility / Order-Flow, per alpha regime,
     shrunk toward the hand-tuned priors and hard-bounded to [0.5x, 1.6x] of each prior.
  2. Regime-Conditioned Option Structure Optimizer — simulates |delta| x DTE grids (and debit
     spreads) per market regime (CALM_EXPANSION / TRANSITION / VOLATILITY_CRISIS), blends in
     realized Signal Vault outcomes, and only moves off the default when the paired edge is
     statistically meaningful.
  3. Champion vs Challenger — purged/embargoed walk-forward evaluation (OOS long-short Sharpe,
     Deflated Sharpe, Brier). Promotion only when the challenger beats the champion over a minimum
     sample floor (margin is relaxed when the drift monitor flags RETRAIN_REQUIRED). Versioned
     generations with automatic and one-click rollback.
  4. Closed-Loop TCA + Adaptive Conformal Inference (ACI) — realized OMS slippage and live option
     bid/ask spreads penalize wide-spread tickers; ACI (alpha_t += gamma * (alpha_target - err_t))
     auto-widens/tightens stop bands to hold ~90% coverage.
  5. Autonomous Alpha Research Agent — seeded evolutionary search over a SAFE feature grammar
     (expressions are JSON data evaluated by a whitelisted interpreter; never eval/exec), with
     purged train IC, held-out OOS validation, Harvey-Liu-Zhu style t > 3 hurdle, orthogonality
     filter (|corr| < 0.6), and a CANDIDATE -> SHADOW -> LIVE -> RETIRED lifecycle with a hard cap
     on total live research weight.

Immutable Safety Constitution: the self-improver can never modify the pre-trade firewall limits,
VPIN/Hawkes circuit breakers, or the kill-switch, and never rewrites or deploys code. "Self-implement"
means automatic, gated, versioned, and reversible promotion of parameters and research factors.
No model guarantees future returns.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

# ── Priors (identical to the hand-tuned constants in the live engines) ─────────

FACTORS: tuple[str, ...] = ("momentum", "mean_reversion", "volatility", "flow")
SENTIMENT_WEIGHT = 0.10
ALPHA_REGIMES: tuple[str, ...] = ("HIGH_VOL_STRESS", "TRENDING", "MEAN_REVERTING")
PRIOR_ALPHA_WEIGHTS: dict[str, dict[str, float]] = {
    "HIGH_VOL_STRESS": {"momentum": 0.27, "mean_reversion": 0.33, "volatility": 0.18, "flow": 0.12},
    "TRENDING": {"momentum": 0.44, "mean_reversion": 0.16, "volatility": 0.14, "flow": 0.16},
    "MEAN_REVERTING": {"momentum": 0.23, "mean_reversion": 0.41, "volatility": 0.14, "flow": 0.12},
}
PRIOR_CIO_EDGE_SCALES: dict[str, float] = {"trend": 1.0, "volatility": 1.0}
MARKET_REGIMES: tuple[str, ...] = ("CALM_EXPANSION", "TRANSITION", "VOLATILITY_CRISIS")
DELTA_GRID: tuple[float, ...] = (0.28, 0.36, 0.42)
DTE_GRID: tuple[int, ...] = (14, 21, 35)
PRIOR_OPTION_POLICY: dict = {"target_abs_delta": 0.36, "target_dte": 21, "structure": "SINGLE_LEG"}

SAFETY_CONSTITUTION: dict = {
    "immutable_controls": [
        "Pre-trade firewall: max order notional, max single-symbol weight, price collar, order-rate limit",
        "Global kill-switch state (only a human operator can reset it)",
        "VPIN toxicity and Hawkes cascade circuit breakers in the CIO veto matrix",
        "Daily loss limits and position caps",
    ],
    "weight_bounds_vs_prior": [0.5, 1.6],
    "max_research_live_weight_total": 0.15,
    "max_research_live_weight_each": 0.05,
    "conformal_multiplier_bounds": [0.8, 1.4],
    "cio_edge_scale_bounds": [0.8, 1.25],
    "option_delta_bounds": [0.25, 0.45],
    "option_dte_bounds": [10, 42],
    "min_oos_days_for_promotion": 40,
    "promotion_sharpe_margin": 0.10,
    "drift_promotion_sharpe_margin": 0.05,
    "promotion_max_brier_degradation": 0.002,
    "min_challenger_deflated_sharpe": 0.50,
    "rollback_sharpe_drop": 1.0,
    "rollback_brier_spike": 0.01,
    "research_min_train_tstat": 3.0,
    "research_min_oos_tstat": 1.5,
    "research_max_abs_corr": 0.60,
    "code_self_modification": (
        "DISABLED: research factors are JSON expressions evaluated by a whitelisted interpreter "
        "(no eval/exec); the system never rewrites source code or deploys itself."
    ),
}

_TS_Z_WINDOW = 42
_ET_CYCLE_HHMM = "16:20"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _r(x, nd: int = 4):
    try:
        v = float(x)
    except Exception:
        return 0.0
    if not math.isfinite(v):
        return 0.0
    return round(v, nd)


# ── Vectorized rolling helpers on [S, T] panels (axis=1 is time) ────────────────

def _roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    S, T = x.shape
    out = np.full((S, T), np.nan)
    if T < w:
        return out
    xx = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    c = np.concatenate([np.zeros((S, 1)), np.cumsum(xx, axis=1)], axis=1)
    out[:, w - 1:] = (c[:, w:] - c[:, :-w]) / float(w)
    return out


def _roll_std(x: np.ndarray, w: int) -> np.ndarray:
    m = _roll_mean(x, w)
    m2 = _roll_mean(np.nan_to_num(x) ** 2, w)
    return np.sqrt(np.clip(m2 - m ** 2, 0.0, None))


def _roll_max(x: np.ndarray, w: int) -> np.ndarray:
    S, T = x.shape
    out = np.full((S, T), np.nan)
    if T >= w:
        win = np.lib.stride_tricks.sliding_window_view(x, w, axis=1)
        out[:, w - 1:] = win.max(axis=2)
    return out


def _roll_min(x: np.ndarray, w: int) -> np.ndarray:
    S, T = x.shape
    out = np.full((S, T), np.nan)
    if T >= w:
        win = np.lib.stride_tricks.sliding_window_view(x, w, axis=1)
        out[:, w - 1:] = win.min(axis=2)
    return out


def _lag_ret(c: np.ndarray, k: int) -> np.ndarray:
    out = np.full(c.shape, np.nan)
    if c.shape[1] > k:
        out[:, k:] = c[:, k:] / np.maximum(c[:, :-k], 1e-9) - 1.0
    return out


def _fwd_ret(c: np.ndarray, h: int) -> np.ndarray:
    out = np.full(c.shape, np.nan)
    if c.shape[1] > h:
        out[:, :-h] = c[:, h:] / np.maximum(c[:, :-h], 1e-9) - 1.0
    return out


def _ema(c: np.ndarray, span: int) -> np.ndarray:
    a = 2.0 / (span + 1.0)
    out = np.empty_like(c)
    out[:, 0] = c[:, 0]
    for t in range(1, c.shape[1]):
        out[:, t] = a * c[:, t] + (1.0 - a) * out[:, t - 1]
    return out


def _rsi(c: np.ndarray, w: int = 14) -> np.ndarray:
    d = np.diff(c, axis=1, prepend=c[:, :1])
    g = _roll_mean(np.clip(d, 0.0, None), w)
    l_ = _roll_mean(np.clip(-d, 0.0, None), w)
    return 100.0 - 100.0 / (1.0 + g / np.maximum(l_, 1e-9))


def _ts_zscore(x: np.ndarray, w: int = _TS_Z_WINDOW) -> np.ndarray:
    m = _roll_mean(x, w)
    s = _roll_std(x, w)
    return np.clip((x - m) / np.maximum(s, 1e-9), -4.0, 4.0)


# ── Panel construction: causal factors + forward returns ────────────────────────

def compute_factor_panel(close: np.ndarray, high: np.ndarray, low: np.ndarray, volume: np.ndarray) -> dict:
    """Recomputes the live alpha engine's four factors causally on a [S, T] OHLCV panel."""
    close = np.maximum(np.asarray(close, dtype=np.float64), 1e-6)
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    volume = np.maximum(np.asarray(volume, dtype=np.float64), 1.0)

    lr = np.zeros_like(close)
    lr[:, 1:] = np.log(close[:, 1:] / close[:, :-1])
    rv20 = _roll_std(lr, 20) * math.sqrt(252.0)
    rv60 = _roll_std(lr, 60) * math.sqrt(252.0)
    ret20, ret60 = _lag_ret(close, 20), _lag_ret(close, 60)
    e9, e21, e50 = _ema(close, 9), _ema(close, 21), _ema(close, 50)
    trend = np.where((e9 > e21) & (e21 > e50), 1.0, np.where((e9 < e21) & (e21 < e50), -1.0, 0.0))
    mom = np.clip((0.55 * ret20 + 0.45 * ret60) / (rv60 * math.sqrt(40 / 252) + 1e-6) + 0.45 * trend, -2.5, 2.5)

    ma20 = _roll_mean(close, 20)
    sd20 = _roll_std(close, 20) + 1e-6
    rsi14 = _rsi(close, 14)
    mr = np.clip(-0.65 * (close - ma20) / sd20 + (50.0 - rsi14) / 25.0, -2.5, 2.5)

    vol_ratio = rv20 / (rv60 + 1e-6)
    vol_score = np.clip((1.05 - vol_ratio) * 2.0, -2.0, 2.0)

    vma20 = _roll_mean(volume, 20) + 1e-6
    vz = volume / vma20 - 1.0
    c5 = np.full_like(close, np.nan)
    c5[:, 5:] = close[:, 5:] - close[:, :-5]
    flow = np.clip(np.sign(np.nan_to_num(c5)) * np.minimum(2.0, np.maximum(0.0, vz + 0.5)), -2.0, 2.0)

    regime = np.where(vol_ratio > 1.25, 0, np.where(np.abs(mom) > 0.85, 1, 2))
    rv_base = _roll_mean(rv20, 100)
    mreg_ratio = rv20 / np.maximum(rv_base, 1e-6)
    mreg = np.where(mreg_ratio < 0.85, 0, np.where(mreg_ratio > 1.25, 2, 1))
    mreg = np.where(np.isfinite(rv_base), mreg, 1)

    return {
        "momentum": mom,
        "mean_reversion": mr,
        "volatility": vol_score,
        "flow": flow,
        "regime": regime,
        "market_regime": mreg,
        "rv20": rv20,
        "fwd1": _fwd_ret(close, 1),
        "fwd5": _fwd_ret(close, 5),
        "fwd21": _fwd_ret(close, 21),
    }


def compute_research_primitives(close: np.ndarray, high: np.ndarray, low: np.ndarray, volume: np.ndarray) -> dict:
    """Whitelisted OHLCV primitives available to the research agent's expression grammar."""
    close = np.maximum(np.asarray(close, dtype=np.float64), 1e-6)
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    volume = np.maximum(np.asarray(volume, dtype=np.float64), 1.0)
    lr = np.zeros_like(close)
    lr[:, 1:] = np.log(close[:, 1:] / close[:, :-1])
    lv = np.log(volume)
    ma10, ma50 = _roll_mean(close, 10), _roll_mean(close, 50)
    hi20, lo20 = _roll_max(high, 20), _roll_min(low, 20)
    rv10 = _roll_std(lr, 10)
    rv63 = _roll_std(lr, 63)
    return {
        "ret3": _lag_ret(close, 3),
        "ret5": _lag_ret(close, 5),
        "ret10": _lag_ret(close, 10),
        "ret21": _lag_ret(close, 21),
        "ret63": _lag_ret(close, 63),
        "vol_ratio": rv10 / np.maximum(rv63, 1e-9),
        "volume_z": (lv - _roll_mean(lv, 20)) / np.maximum(_roll_std(lv, 20), 1e-6),
        "dist_ma10": close / np.maximum(ma10, 1e-9) - 1.0,
        "dist_ma50": close / np.maximum(ma50, 1e-9) - 1.0,
        "rsi14": (_rsi(close, 14) - 50.0) / 50.0,
        "range_pos20": (close - lo20) / np.maximum(hi20 - lo20, 1e-9) - 0.5,
        "realized_vol20": _roll_std(lr, 20) * math.sqrt(252.0),
    }


PRIMITIVE_NAMES: tuple[str, ...] = (
    "ret3", "ret5", "ret10", "ret21", "ret63", "vol_ratio", "volume_z",
    "dist_ma10", "dist_ma50", "rsi14", "range_pos20", "realized_vol20",
)
_UNARY_OPS = ("tsz", "neg", "sign")
_BINARY_OPS = ("add", "sub", "mul")


def evaluate_expression(expr: dict, prims: dict, depth: int = 0) -> np.ndarray:
    """Safe interpreter: only whitelisted primitives and operators; no eval/exec."""
    if depth > 4 or not isinstance(expr, dict):
        raise ValueError("invalid expression")
    if "p" in expr:
        name = str(expr["p"])
        if name not in PRIMITIVE_NAMES:
            raise ValueError(f"primitive not allowed: {name}")
        return prims[name]
    op = str(expr.get("op", ""))
    if op in _UNARY_OPS:
        a = evaluate_expression(expr["a"], prims, depth + 1)
        if op == "tsz":
            return _ts_zscore(a)
        if op == "neg":
            return -a
        return np.sign(a)
    if op in _BINARY_OPS:
        a = evaluate_expression(expr["a"], prims, depth + 1)
        b = evaluate_expression(expr["b"], prims, depth + 1)
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        return a * b
    raise ValueError(f"operator not allowed: {op}")


def expression_to_text(expr: dict) -> str:
    if "p" in expr:
        return str(expr["p"])
    op = expr.get("op")
    if op == "tsz":
        return f"z({expression_to_text(expr['a'])})"
    if op == "neg":
        return f"-{expression_to_text(expr['a'])}"
    if op == "sign":
        return f"sign({expression_to_text(expr['a'])})"
    sym = {"add": "+", "sub": "-", "mul": "×"}.get(op, "?")
    return f"({expression_to_text(expr['a'])} {sym} {expression_to_text(expr['b'])})"


def _random_expression(rng: np.random.Generator) -> dict:
    p1, p2 = rng.choice(PRIMITIVE_NAMES, size=2, replace=False)
    form = int(rng.integers(0, 5))
    z1 = {"op": "tsz", "a": {"p": str(p1)}}
    z2 = {"op": "tsz", "a": {"p": str(p2)}}
    if form == 0:
        return z1
    if form == 1:
        return {"op": "neg", "a": z1}
    if form == 2:
        return {"op": "mul", "a": z1, "b": z2}
    if form == 3:
        return {"op": "sub", "a": z1, "b": z2}
    return {"op": "mul", "a": {"op": "sign", "a": z1}, "b": z2}


def _mutate_expression(expr: dict, rng: np.random.Generator) -> dict:
    e = json.loads(json.dumps(expr))
    choice = int(rng.integers(0, 3))

    def _swap_prim(node):
        if "p" in node:
            node["p"] = str(rng.choice(PRIMITIVE_NAMES))
            return True
        for k in ("a", "b"):
            if k in node and rng.random() < 0.6 and _swap_prim(node[k]):
                return True
        for k in ("a", "b"):
            if k in node and _swap_prim(node[k]):
                return True
        return False

    if choice == 0:
        _swap_prim(e)
        return e
    if choice == 1:
        return e["a"] if e.get("op") == "neg" else {"op": "neg", "a": e}
    if e.get("op") in _BINARY_OPS:
        e["op"] = str(rng.choice([o for o in _BINARY_OPS if o != e["op"]]))
        return e
    return {"op": "mul", "a": e, "b": {"op": "tsz", "a": {"p": str(rng.choice(PRIMITIVE_NAMES))}}}


# ── Statistics ──────────────────────────────────────────────────────────────────

def _rank_ic_series(F: np.ndarray, Y: np.ndarray, dates, min_names: int = 5, mask: np.ndarray | None = None) -> np.ndarray:
    """Cross-sectional Spearman IC per date."""
    out = []
    for t in dates:
        f = F[:, t]
        y = Y[:, t]
        ok = np.isfinite(f) & np.isfinite(y)
        if mask is not None:
            ok &= mask[:, t]
        if int(ok.sum()) < min_names:
            out.append(np.nan)
            continue
        fr = np.argsort(np.argsort(f[ok])).astype(np.float64)
        yr = np.argsort(np.argsort(y[ok])).astype(np.float64)
        fr -= fr.mean()
        yr -= yr.mean()
        den = math.sqrt(float(np.sum(fr * fr) * np.sum(yr * yr)))
        out.append(float(np.sum(fr * yr) / den) if den > 0 else np.nan)
    return np.asarray(out, dtype=np.float64)


def _ic_stats(ic: np.ndarray, horizon: int = 5) -> tuple[float, float, int]:
    v = ic[np.isfinite(ic)]
    n = int(v.size)
    if n < 5:
        return 0.0, 0.0, n
    m = float(v.mean())
    s = float(v.std(ddof=1)) or 1e-9
    t = m / s * math.sqrt(n / max(1.0, float(horizon)))
    return m, t, n


def _sharpe_dsr(rets: np.ndarray, n_trials: int, periods_per_year: float = 252.0) -> dict:
    r = rets[np.isfinite(rets)]
    n = int(r.size)
    if n < 10:
        return {"sharpe": 0.0, "deflated_sharpe": 0.0, "n": n, "mean_bps": 0.0}
    mu, sd = float(r.mean()), float(r.std(ddof=1)) or 1e-9
    sr = mu / sd
    skew = float(np.mean(((r - mu) / sd) ** 3))
    kurt = float(np.mean(((r - mu) / sd) ** 4))
    gamma = 0.5772156649
    N = max(2, int(n_trials))
    sr0 = math.sqrt(1.0 / (n - 1)) * ((1 - gamma) * float(ndtri(1 - 1.0 / N)) + gamma * float(ndtri(1 - 1.0 / (N * math.e))))
    denom = math.sqrt(max(1e-6, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr))
    dsr = float(ndtr((sr - sr0) * math.sqrt(n - 1) / denom))
    return {
        "sharpe": _r(sr * math.sqrt(periods_per_year), 3),
        "deflated_sharpe": _r(dsr, 3),
        "n": n,
        "mean_bps": _r(mu * 1e4, 2),
    }


def _bs_price(S, K, T, r, sig, is_call):
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.maximum(np.asarray(T, dtype=np.float64), 1.0 / 365.0)
    sig = np.maximum(np.asarray(sig, dtype=np.float64), 1e-4)
    vt = sig * np.sqrt(T)
    d1 = (np.log(np.maximum(S, 1e-9) / np.maximum(K, 1e-9)) + (r + 0.5 * sig * sig) * T) / vt
    d2 = d1 - vt
    disc = np.exp(-r * T)
    call = S * ndtr(d1) - K * disc * ndtr(d2)
    put = K * disc * ndtr(-d2) - S * ndtr(-d1)
    return np.where(is_call, call, put)


def _strike_from_delta(S, T, r, sig, abs_delta, is_call):
    d1 = np.where(is_call, ndtri(abs_delta), ndtri(1.0 - abs_delta))
    vt = sig * np.sqrt(T)
    return S * np.exp(-(d1 * vt - (r + 0.5 * sig * sig) * T))


# ── Persistence (SQLite, optional PostgreSQL mirror via DATABASE_URL) ───────────

_DDL = [
    """CREATE TABLE IF NOT EXISTS si_generations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        version INTEGER NOT NULL UNIQUE,
        created_utc TEXT NOT NULL,
        parent_version INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL,
        is_champion INTEGER NOT NULL DEFAULT 0,
        params_json TEXT NOT NULL,
        metrics_json TEXT NOT NULL DEFAULT '{}',
        note TEXT NOT NULL DEFAULT ''
    )""",
    """CREATE TABLE IF NOT EXISTS si_research_factors (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        signature TEXT NOT NULL UNIQUE,
        expr_json TEXT NOT NULL,
        display TEXT NOT NULL,
        status TEXT NOT NULL,
        created_utc TEXT NOT NULL,
        updated_utc TEXT NOT NULL,
        train_ic REAL NOT NULL DEFAULT 0,
        train_t REAL NOT NULL DEFAULT 0,
        oos_ic REAL NOT NULL DEFAULT 0,
        oos_t REAL NOT NULL DEFAULT 0,
        fwd_ic REAL NOT NULL DEFAULT 0,
        max_corr REAL NOT NULL DEFAULT 0,
        weight REAL NOT NULL DEFAULT 0,
        pass_streak INTEGER NOT NULL DEFAULT 0,
        fail_streak INTEGER NOT NULL DEFAULT 0,
        cycles INTEGER NOT NULL DEFAULT 0
    )""",
    """CREATE TABLE IF NOT EXISTS si_option_policy (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_utc TEXT NOT NULL,
        cycle_id INTEGER NOT NULL,
        regime TEXT NOT NULL,
        target_abs_delta REAL NOT NULL,
        target_dte INTEGER NOT NULL,
        structure TEXT NOT NULL,
        best_ev_roi_pct REAL NOT NULL,
        default_ev_roi_pct REAL NOT NULL,
        n_samples INTEGER NOT NULL,
        t_stat REAL NOT NULL,
        adopted INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS si_conformal_state (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_utc TEXT NOT NULL,
        alpha_t REAL NOT NULL,
        coverage REAL NOT NULL,
        multiplier REAL NOT NULL,
        n_dates INTEGER NOT NULL,
        history_json TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS si_tca_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_utc TEXT NOT NULL,
        symbol TEXT NOT NULL,
        rel_spread_pct REAL NOT NULL,
        slippage_bps REAL NOT NULL,
        source TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS si_cycles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        started_utc TEXT NOT NULL,
        finished_utc TEXT NOT NULL,
        trigger_source TEXT NOT NULL,
        data_mode TEXT NOT NULL,
        duration_s REAL NOT NULL,
        summary_json TEXT NOT NULL
    )""",
]


class SelfImprovementStore:
    """Dual-backend store: PostgreSQL when DATABASE_URL is set (and psycopg is importable), else SQLite."""

    def __init__(self, db_path: str | Path = "data/self_improvement.db", use_database_url: bool = True):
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
        self._init()

    @property
    def backend(self) -> str:
        return "POSTGRESQL" if self._pg is not None else "SQLITE"

    def _init(self):
        if self._pg is not None:
            try:
                with self._pg.connect(self.database_url, autocommit=True) as conn:
                    for ddl in _DDL:
                        conn.execute(ddl.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY"))
                return
            except Exception:
                self._pg = None
        with sqlite3.connect(self.db_path) as conn:
            for ddl in _DDL:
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

    def execute(self, sql: str, args: tuple = ()) -> None:
        with self._cursor() as (conn, ph):
            conn.execute(sql.replace("?", ph), args)

    def query(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._cursor() as (conn, ph):
            rows = conn.execute(sql.replace("?", ph), args).fetchall()
            return [dict(r) for r in rows]


# ── The engine ──────────────────────────────────────────────────────────────────

class SelfImprovingQuantEngine:
    def __init__(self, db_path: str | Path = "data/self_improvement.db", use_database_url: bool = True):
        self.store = SelfImprovementStore(db_path, use_database_url=use_database_url)
        self._lock = threading.Lock()
        self._running = False
        self._last_cycle_summary: dict | None = None
        self._active: dict = {}
        self._seed_factory_generation()
        self._refresh_active()

    # ---------- active-state accessors used by live engines (fast, in-memory) ----------

    def _seed_factory_generation(self):
        if self.store.query("SELECT version FROM si_generations LIMIT 1"):
            return
        params = {
            "alpha_weights": json.loads(json.dumps(PRIOR_ALPHA_WEIGHTS)),
            "cio_edge_scales": dict(PRIOR_CIO_EDGE_SCALES),
            "learner": "FACTORY_PRIOR",
        }
        self.store.execute(
            "INSERT INTO si_generations (version, created_utc, parent_version, status, is_champion, params_json, metrics_json, note) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (1, _now_iso(), 0, "CHAMPION", 1, json.dumps(params), "{}", "Factory prior (hand-tuned weights)"),
        )

    def _refresh_active(self):
        champ = self.store.query("SELECT * FROM si_generations WHERE is_champion = 1 ORDER BY version DESC LIMIT 1")
        params = json.loads(champ[0]["params_json"]) if champ else {}
        weights = params.get("alpha_weights") or PRIOR_ALPHA_WEIGHTS
        cio = params.get("cio_edge_scales") or PRIOR_CIO_EDGE_SCALES

        policy = {rg: dict(PRIOR_OPTION_POLICY) for rg in MARKET_REGIMES}
        last = self.store.query("SELECT MAX(cycle_id) AS c FROM si_option_policy")
        if last and last[0].get("c") is not None:
            for row in self.store.query("SELECT * FROM si_option_policy WHERE cycle_id = ?", (int(last[0]["c"]),)):
                if row["regime"] in policy:
                    policy[row["regime"]] = {
                        "target_abs_delta": float(row["target_abs_delta"]),
                        "target_dte": int(row["target_dte"]),
                        "structure": str(row["structure"]),
                    }

        conf = self.store.query("SELECT * FROM si_conformal_state ORDER BY id DESC LIMIT 1")
        mult = float(conf[0]["multiplier"]) if conf else 1.0

        live = self.store.query("SELECT * FROM si_research_factors WHERE status = 'LIVE' ORDER BY weight DESC")
        live_factors = [{"expr": json.loads(r["expr_json"]), "weight": float(r["weight"]), "display": r["display"]} for r in live]

        cycles = self.store.query("SELECT summary_json FROM si_cycles ORDER BY id DESC LIMIT 1")
        market_regime = "TRANSITION"
        if cycles:
            try:
                market_regime = json.loads(cycles[0]["summary_json"]).get("market_regime", "TRANSITION")
            except Exception:
                pass

        self._active = {
            "champion_version": int(champ[0]["version"]) if champ else 1,
            "alpha_weights": weights,
            "cio_edge_scales": cio,
            "option_policy": policy,
            "conformal_multiplier": mult,
            "live_factors": live_factors,
            "market_regime": market_regime if market_regime in MARKET_REGIMES else "TRANSITION",
            "tca": self._compute_tca_penalties(),
        }

    def get_status_light(self) -> dict:
        return {
            "champion_version": int(self._active.get("champion_version", 1)),
            "market_regime": self._active.get("market_regime", "TRANSITION"),
            "conformal_band_multiplier": self.get_conformal_band_multiplier(),
            "live_research_factors": len(self._active.get("live_factors") or []),
        }

    def get_alpha_weights(self, regime: str) -> dict:
        w = (self._active.get("alpha_weights") or PRIOR_ALPHA_WEIGHTS).get(regime) or PRIOR_ALPHA_WEIGHTS.get(regime) or PRIOR_ALPHA_WEIGHTS["MEAN_REVERTING"]
        out = {f: float(w.get(f, PRIOR_ALPHA_WEIGHTS["MEAN_REVERTING"][f])) for f in FACTORS}
        out["sentiment"] = SENTIMENT_WEIGHT
        return out

    def get_cio_edge_scales(self) -> dict:
        lo, hi = SAFETY_CONSTITUTION["cio_edge_scale_bounds"]
        c = self._active.get("cio_edge_scales") or PRIOR_CIO_EDGE_SCALES
        return {k: float(np.clip(float(c.get(k, 1.0)), lo, hi)) for k in PRIOR_CIO_EDGE_SCALES}

    def get_option_policy(self, regime: str | None = None) -> dict:
        rg = regime if regime in MARKET_REGIMES else self._active.get("market_regime", "TRANSITION")
        pol = dict((self._active.get("option_policy") or {}).get(rg) or PRIOR_OPTION_POLICY)
        dlo, dhi = SAFETY_CONSTITUTION["option_delta_bounds"]
        tlo, thi = SAFETY_CONSTITUTION["option_dte_bounds"]
        pol["target_abs_delta"] = float(np.clip(pol["target_abs_delta"], dlo, dhi))
        pol["target_dte"] = int(np.clip(pol["target_dte"], tlo, thi))
        pol["regime"] = rg
        return pol

    def get_conformal_band_multiplier(self) -> float:
        lo, hi = SAFETY_CONSTITUTION["conformal_multiplier_bounds"]
        return float(np.clip(float(self._active.get("conformal_multiplier", 1.0)), lo, hi))

    def get_tca_penalty_points(self, symbol: str) -> float:
        return float((self._active.get("tca") or {}).get(str(symbol).upper(), {}).get("penalty_pts", 0.0))

    def compute_research_overlay(self, closes, highs, lows, volumes) -> float:
        """Contribution of LIVE research factors to a single symbol's composite z-score (0.0 if none)."""
        live = self._active.get("live_factors") or []
        if not live:
            return 0.0
        try:
            prims = compute_research_primitives(
                np.asarray(closes, dtype=np.float64)[None, :],
                np.asarray(highs, dtype=np.float64)[None, :],
                np.asarray(lows, dtype=np.float64)[None, :],
                np.asarray(volumes, dtype=np.float64)[None, :],
            )
            total, wsum = 0.0, 0.0
            cap = SAFETY_CONSTITUTION["max_research_live_weight_total"]
            for lf in live:
                w = min(float(lf["weight"]), SAFETY_CONSTITUTION["max_research_live_weight_each"])
                if wsum + w > cap + 1e-9:
                    break
                v = float(evaluate_expression(lf["expr"], prims)[0, -1])
                if math.isfinite(v):
                    total += w * float(np.clip(v, -2.5, 2.5))
                    wsum += w
            return float(np.clip(total, -0.4, 0.4))
        except Exception:
            return 0.0

    # ---------- TCA ----------

    def record_option_quote(self, symbol: str, bid: float, ask: float, source: str = "TOP5_OPTION_QUOTE") -> None:
        try:
            bid, ask = float(bid), float(ask)
            mid = (bid + ask) / 2.0
            if mid <= 0.0 or ask < bid:
                return
            self.store.execute(
                "INSERT INTO si_tca_events (created_utc, symbol, rel_spread_pct, slippage_bps, source) VALUES (?, ?, ?, ?, ?)",
                (_now_iso(), str(symbol).upper(), round((ask - bid) / mid * 100.0, 3), 0.0, source),
            )
        except Exception:
            pass

    def _ingest_oms_slippage(self) -> int:
        """Pulls realized equity fill slippage from the paper OMS blotter into TCA events (idempotent by timestamp)."""
        try:
            from src_python.oms_engine import OMS_ENGINE
            last = self.store.query("SELECT MAX(created_utc) AS m FROM si_tca_events WHERE source = 'OMS_FILL'")
            since = (last[0].get("m") if last else None) or ""
            with sqlite3.connect(OMS_ENGINE.db_path) as conn:
                rows = conn.execute(
                    "SELECT timestamp_utc, symbol, limit_price, fill_price FROM orders "
                    "WHERE status != 'REJECTED' AND fill_price > 0 AND timestamp_utc > ? ORDER BY id DESC LIMIT 500",
                    (since,),
                ).fetchall()
            n = 0
            for ts, sym, lp, fp in rows:
                if float(lp) <= 0:
                    continue
                bps = abs(float(fp) - float(lp)) / float(lp) * 1e4
                self.store.execute(
                    "INSERT INTO si_tca_events (created_utc, symbol, rel_spread_pct, slippage_bps, source) VALUES (?, ?, ?, ?, ?)",
                    (str(ts), str(sym).upper(), 0.0, round(bps, 3), "OMS_FILL"),
                )
                n += 1
            return n
        except Exception:
            return 0

    def _compute_tca_penalties(self) -> dict:
        try:
            rows = self.store.query(
                "SELECT symbol, rel_spread_pct, slippage_bps, source FROM si_tca_events ORDER BY id DESC LIMIT 4000"
            )
        except Exception:
            return {}
        agg: dict[str, dict] = {}
        for r in rows:
            a = agg.setdefault(r["symbol"], {"spreads": [], "slips": []})
            if r["source"] == "OMS_FILL":
                if len(a["slips"]) < 30:
                    a["slips"].append(float(r["slippage_bps"]))
            elif len(a["spreads"]) < 30:
                a["spreads"].append(float(r["rel_spread_pct"]))
        out = {}
        for sym, a in agg.items():
            n = len(a["spreads"]) + len(a["slips"])
            sp = float(np.mean(a["spreads"])) if a["spreads"] else 0.0
            sl = float(np.mean(a["slips"])) if a["slips"] else 0.0
            pen = float(np.clip(0.12 * sp + 0.03 * sl, 0.0, 6.0)) if n >= 3 else 0.0
            out[sym] = {
                "avg_option_spread_pct": round(sp, 2),
                "avg_fill_slippage_bps": round(sl, 2),
                "observations": n,
                "penalty_pts": round(pen, 2),
            }
        return out

    # ---------- data ----------

    @staticmethod
    def _build_panel(prefer_live: bool, max_symbols: int = 28, n_days: int = 400) -> dict:
        from src_python.live_market_data import MARKET_DATA_HUB, get_alpha_universe_specs

        specs = [s for s in get_alpha_universe_specs("all_potential") if s.get("tier") != "ETF"][:max_symbols]
        MARKET_DATA_HUB.prefer_live = prefer_live

        def _fetch(spec):
            try:
                d = MARKET_DATA_HUB.get_ohlcv(spec["symbol"], n_days=n_days)
                return spec["symbol"], d
            except Exception:
                return spec["symbol"], None

        if prefer_live:
            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(_fetch, specs))
        else:
            results = [_fetch(s) for s in specs]
        good = [(s, d) for s, d in results if d is not None and len(d.get("close", [])) >= 180]
        if len(good) < 8:
            raise RuntimeError("insufficient OHLCV history for self-improvement panel")
        T = min(len(d["close"]) for _, d in good)
        T = min(T, n_days)

        def _stack(key):
            return np.vstack([np.asarray(d[key], dtype=np.float64)[-T:] for _, d in good])

        data_mode = "LIVE" if prefer_live else "OFFLINE_SYNTHETIC"
        try:
            srcs = {str(d.get("source", "")) for _, d in good}
            if prefer_live and srcs and all("synthetic" in s.lower() for s in srcs if s):
                data_mode = "SYNTHETIC_FALLBACK"
        except Exception:
            pass
        return {
            "symbols": [s for s, _ in good],
            "close": _stack("close"),
            "high": _stack("high"),
            "low": _stack("low"),
            "volume": _stack("volume"),
            "T": T,
            "data_mode": data_mode,
        }

    # ---------- pillar 1: factor weights ----------

    @staticmethod
    def _composite(fp: dict, weights: dict, t_slice=None) -> np.ndarray:
        reg = fp["regime"]
        comp = np.zeros_like(fp["momentum"])
        for code, rg in enumerate(ALPHA_REGIMES):
            w = weights[rg]
            part = sum(w[f] * fp[f] for f in FACTORS)
            comp = np.where(reg == code, part, comp)
        return np.clip(comp, -2.5, 2.5)

    @staticmethod
    def _bound_and_normalize(learned: dict, prior: dict) -> dict:
        lo, hi = SAFETY_CONSTITUTION["weight_bounds_vs_prior"]
        target_sum = sum(prior.values())
        raw = {f: max(1e-6, float(learned[f])) for f in FACTORS}
        tau_lo, tau_hi = 1e-6, 1e6
        for _ in range(48):
            mid = 0.5 * (tau_lo + tau_hi)
            s = sum(float(np.clip(mid * raw[f], lo * prior[f], hi * prior[f])) for f in FACTORS)
            if s < target_sum:
                tau_lo = mid
            else:
                tau_hi = mid
        tau = 0.5 * (tau_lo + tau_hi)
        return {
            f: round(float(np.clip(tau * raw[f], lo * prior[f], hi * prior[f])), 4)
            for f in FACTORS
        }

    def _learn_factor_weights(self, fp: dict, train_dates: list[int]) -> tuple[dict, dict]:
        weights, diag = {}, {}
        S = fp["momentum"].shape[0]
        for code, rg in enumerate(ALPHA_REGIMES):
            prior = PRIOR_ALPHA_WEIGHTS[rg]
            mask = fp["regime"] == code
            ic_rows = np.vstack([_rank_ic_series(fp[f], fp["fwd5"], train_dates, min_names=4, mask=mask) for f in FACTORS]).T
            ic_stats = {f: _ic_stats(ic_rows[:, i]) for i, f in enumerate(FACTORS)}

            # Hedge (multiplicative weights) on non-overlapping IC gains
            logw = np.log(np.array([prior[f] for f in FACTORS]))
            for row in ic_rows[::5]:
                if np.all(np.isfinite(row)):
                    logw += 2.0 * row
            hw = np.exp(logw - logw.max())
            hw = hw / hw.sum()

            # Ridge on cross-sectionally standardized factors -> fwd5 (non-overlapping dates)
            X, Y = [], []
            for t in train_dates[::5]:
                ok = mask[:, t] & np.isfinite(fp["fwd5"][:, t])
                for f in FACTORS:
                    ok &= np.isfinite(fp[f][:, t])
                if int(ok.sum()) < 4:
                    continue
                cols = []
                for f in FACTORS:
                    v = fp[f][ok, t]
                    cols.append((v - v.mean()) / (v.std() + 1e-9))
                y = fp["fwd5"][ok, t]
                X.append(np.vstack(cols).T)
                Y.append((y - y.mean()) / (y.std() + 1e-9))
            n_obs = int(sum(len(y) for y in Y))
            if n_obs >= 30:
                Xm, Ym = np.vstack(X), np.concatenate(Y)
                lam = 0.10 * n_obs
                beta = np.linalg.solve(Xm.T @ Xm + lam * np.eye(len(FACTORS)), Xm.T @ Ym)
                pos = np.clip(beta, 0.0, None)
                rw = pos / pos.sum() if pos.sum() > 1e-9 else np.array([prior[f] for f in FACTORS]) / sum(prior.values())
            else:
                beta = np.zeros(len(FACTORS))
                rw = np.array([prior[f] for f in FACTORS]) / sum(prior.values())

            pvec = np.array([prior[f] for f in FACTORS]) / sum(prior.values())
            learned = 0.5 * hw + 0.5 * rw
            kappa = n_obs / (n_obs + 400.0)
            blended = (1.0 - kappa) * pvec + kappa * learned
            w = self._bound_and_normalize({f: float(blended[i]) for i, f in enumerate(FACTORS)}, prior)
            weights[rg] = w
            diag[rg] = {
                "observations": n_obs,
                "shrinkage_kappa": _r(kappa, 3),
                "train_ic": {f: _r(ic_stats[f][0]) for f in FACTORS},
                "train_ic_t": {f: _r(ic_stats[f][1], 2) for f in FACTORS},
                "ridge_beta": {f: _r(beta[i]) for i, f in enumerate(FACTORS)},
                "prior": dict(prior),
                "learned": w,
            }
            _ = S
        return weights, diag

    def _tilted(self, factor: str, mult: float = 1.25) -> dict:
        out = {}
        for rg in ALPHA_REGIMES:
            prior = PRIOR_ALPHA_WEIGHTS[rg]
            raw = {f: prior[f] * (mult if f == factor else 1.0) for f in FACTORS}
            out[rg] = self._bound_and_normalize(raw, prior)
        return out

    def _evaluate_weights(self, fp: dict, weights: dict, dates: list[int], n_trials: int) -> dict:
        comp = self._composite(fp, weights)
        ls = []
        for t in dates:
            c, y = comp[:, t], fp["fwd1"][:, t]
            ok = np.isfinite(c) & np.isfinite(y)
            if int(ok.sum()) < 6:
                continue
            cc, yy = c[ok], y[ok]
            order = np.argsort(cc)
            k = max(2, len(cc) // 3)
            ls.append(float(yy[order[-k:]].mean() - yy[order[:k]].mean()))
        perf = _sharpe_dsr(np.asarray(ls), n_trials)
        probs, outs = [], []
        for t in dates:
            c, y = comp[:, t], fp["fwd5"][:, t]
            ok = np.isfinite(c) & np.isfinite(y)
            probs.append(1.0 / (1.0 + np.exp(-1.2 * c[ok])))
            outs.append((y[ok] > 0).astype(np.float64))
        p = np.concatenate(probs) if probs else np.array([0.5])
        o = np.concatenate(outs) if outs else np.array([0.5])
        ic = _ic_stats(_rank_ic_series(comp, fp["fwd5"], dates))
        perf.update({
            "brier": _r(float(np.mean((p - o) ** 2)), 4),
            "hit_rate_pct": _r(float(np.mean((p > 0.5) == (o > 0.5)) * 100.0), 2),
            "oos_ic_5d": _r(ic[0]),
            "oos_ic_t": _r(ic[1], 2),
        })
        return perf

    # ---------- pillar 2: regime option policy ----------

    def _learn_option_policy(self, fp: dict, comp: np.ndarray, close: np.ndarray, dates: list[int]) -> dict:
        r = 0.043
        hold_days, hold_cal = 5, 7.0
        rows_s, rows_t = [], []
        for t in dates[::2]:
            if t + hold_days >= close.shape[1]:
                continue
            for s in range(close.shape[0]):
                if abs(float(comp[s, t])) >= 0.28 and np.isfinite(fp["rv20"][s, t]):
                    rows_s.append(s)
                    rows_t.append(t)
        if len(rows_s) < 30:
            return {rg: {"adopted": False, "n_samples": len(rows_s), **PRIOR_OPTION_POLICY} for rg in MARKET_REGIMES}
        si, ti = np.asarray(rows_s), np.asarray(rows_t)
        S0 = close[si, ti]
        S1 = close[si, ti + hold_days]
        is_call = comp[si, ti] > 0
        iv = np.clip(fp["rv20"][si, ti] * 1.10, 0.15, 1.20)
        mreg = fp["market_regime"][si, ti]

        # Realized Signal Vault outcomes grouped by nearest (|delta|, DTE) bucket
        vault_buckets: dict[tuple, list] = {}
        try:
            from src_python.signal_vault import SIGNAL_VAULT
            with sqlite3.connect(SIGNAL_VAULT.db_path) as conn:
                vrows = conn.execute(
                    "SELECT option_delta, dte_days, est_option_roi_pct FROM signal_vault_ledger "
                    "WHERE status IN ('HIT_PT1','HIT_PT2','STOPPED_OUT','EXPIRED') LIMIT 2000"
                ).fetchall()
            for dl, dte, roi in vrows:
                dk = min(DELTA_GRID, key=lambda g: abs(g - abs(float(dl))))
                tk = min(DTE_GRID, key=lambda g: abs(g - int(dte)))
                vault_buckets.setdefault((dk, tk), []).append(float(roi) / 100.0)
        except Exception:
            pass

        sims: dict[tuple, np.ndarray] = {}
        spreads: dict[tuple, np.ndarray] = {}
        for d in DELTA_GRID:
            for D in DTE_GRID:
                T0, T1 = D / 365.0, max(1.0, D - hold_cal) / 365.0
                K = _strike_from_delta(S0, T0, r, iv, d, is_call)
                p0 = np.maximum(_bs_price(S0, K, T0, r, iv, is_call), 0.05)
                p1 = _bs_price(S1, K, T1, r, iv, is_call)
                cost = 0.03 + 0.02 * (0.42 - d) / 0.14
                sims[(d, D)] = np.clip((p1 - p0) / p0 - cost, -1.0, 5.0)
                d2 = max(0.12, d - 0.16)
                K2 = _strike_from_delta(S0, T0, r, iv, d2, is_call)
                q0 = _bs_price(S0, K2, T0, r, iv, is_call)
                q1 = _bs_price(S1, K2, T1, r, iv, is_call)
                debit = np.maximum(p0 - q0, 0.05)
                spreads[(d, D)] = np.clip(((p1 - q1) - debit) / debit - 1.5 * cost, -1.0, 5.0)

        default_key = (PRIOR_OPTION_POLICY["target_abs_delta"], PRIOR_OPTION_POLICY["target_dte"])
        out = {}
        for code, rg in enumerate(MARKET_REGIMES):
            m = mreg == code
            n = int(m.sum())
            grid = []
            best_key, best_mean = default_key, -9.0
            for key, roi in sims.items():
                v = roi[m]
                mean = float(v.mean()) if n else 0.0
                vb = vault_buckets.get(key, [])
                if len(vb) >= 15:
                    mean = 0.5 * mean + 0.5 * float(np.mean(vb))
                grid.append({"abs_delta": key[0], "dte": key[1], "ev_roi_pct": _r(mean * 100.0, 2), "vault_n": len(vb)})
                if mean > best_mean:
                    best_key, best_mean = key, mean
            if n >= 2:
                diff = sims[best_key][m] - sims[default_key][m]
                t_stat = float(diff.mean() / (diff.std(ddof=1) + 1e-9) * math.sqrt(n / 5.0)) if n > 2 else 0.0
            else:
                t_stat = 0.0
            adopted = bool(n >= 40 and t_stat > 2.0 and best_mean > 0.0 and best_key != default_key)
            chosen = best_key if adopted else default_key
            single, spread = sims[chosen][m], spreads[chosen][m]
            structure = "SINGLE_LEG"
            if n >= 40:
                sr_single = float(single.mean() / (single.std() + 1e-9))
                sr_spread = float(spread.mean() / (spread.std() + 1e-9))
                if float(spread.mean()) > 0 and sr_spread > sr_single + 0.05:
                    structure = "DEBIT_SPREAD"
            default_mean = float(sims[default_key][m].mean()) if n else 0.0
            out[rg] = {
                "target_abs_delta": float(chosen[0]),
                "target_dte": int(chosen[1]),
                "structure": structure,
                "adopted": adopted,
                "n_samples": n,
                "t_stat": _r(t_stat, 2),
                "best_ev_roi_pct": _r(best_mean * 100.0, 2),
                "default_ev_roi_pct": _r(default_mean * 100.0, 2),
                "grid": grid,
            }
        return out

    # ---------- pillar 4: adaptive conformal inference ----------

    def _run_aci(self, fp: dict, close: np.ndarray, dates: list[int], alpha_target: float = 0.10, gamma: float = 0.02) -> dict:
        alpha_t = alpha_target
        hist, errs = [], []
        q_ref = float(ndtri(1.0 - alpha_target / 2.0))
        for t in dates[-160:]:
            if t + 5 >= close.shape[1]:
                continue
            rv = fp["rv20"][:, t]
            ok = np.isfinite(rv)
            if int(ok.sum()) < 5:
                continue
            q = float(ndtri(1.0 - float(np.clip(alpha_t, 0.01, 0.40)) / 2.0))
            hw = q * rv[ok] / math.sqrt(252.0) * math.sqrt(5.0)
            realized = np.abs(np.log(close[ok, t + 5] / close[ok, t]))
            err = float(np.mean(realized > hw))
            errs.append(err)
            alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - err), 0.01, 0.40))
            hist.append(round(1.0 - err, 3))
        q_now = float(ndtri(1.0 - alpha_t / 2.0))
        mult = q_now / q_ref

        stop_rate, n_res = None, 0
        try:
            from src_python.signal_vault import SIGNAL_VAULT
            with sqlite3.connect(SIGNAL_VAULT.db_path) as conn:
                rows = conn.execute(
                    "SELECT status FROM signal_vault_ledger WHERE status IN ('HIT_PT1','HIT_PT2','STOPPED_OUT') LIMIT 2000"
                ).fetchall()
            n_res = len(rows)
            if n_res >= 20:
                stop_rate = sum(1 for (s,) in rows if s == "STOPPED_OUT") / n_res
                mult *= float(np.clip(1.0 + 0.5 * (stop_rate - 0.40), 0.95, 1.10))
        except Exception:
            pass
        lo, hi = SAFETY_CONSTITUTION["conformal_multiplier_bounds"]
        mult = float(np.clip(mult, lo, hi))
        coverage = float(1.0 - np.mean(errs[-60:])) if errs else 1.0 - alpha_target
        return {
            "alpha_target": alpha_target,
            "gamma": gamma,
            "alpha_t": _r(alpha_t, 4),
            "realized_coverage_60d": _r(coverage, 4),
            "target_coverage": 1.0 - alpha_target,
            "band_multiplier": _r(mult, 4),
            "vault_stop_out_rate": _r(stop_rate, 3) if stop_rate is not None else None,
            "vault_resolved_signals": n_res,
            "n_dates": len(errs),
            "coverage_history": hist[-60:],
        }

    # ---------- pillar 5b: autonomous research agent ----------

    def _run_research_agent(self, prims: dict, fp: dict, train_dates: list[int], test_dates: list[int], seed: int) -> dict:
        rng = np.random.default_rng(seed)
        valid_t = sorted(set(train_dates) | set(test_dates))
        base = {f: fp[f] for f in FACTORS}
        existing = self.store.query("SELECT * FROM si_research_factors WHERE status != 'RETIRED'")
        lib_vals = {}
        for row in existing:
            try:
                lib_vals[row["signature"]] = evaluate_expression(json.loads(row["expr_json"]), prims)
            except Exception:
                continue

        def _pooled_corr(a: np.ndarray, b: np.ndarray) -> float:
            x, y = a[:, valid_t].ravel(), b[:, valid_t].ravel()
            ok = np.isfinite(x) & np.isfinite(y)
            if int(ok.sum()) < 50:
                return 0.0
            c = np.corrcoef(x[ok], y[ok])[0, 1]
            return float(c) if math.isfinite(c) else 0.0

        def _score(expr: dict) -> dict | None:
            try:
                V = evaluate_expression(expr, prims)
            except Exception:
                return None
            tr = _ic_stats(_rank_ic_series(V, fp["fwd5"], train_dates))
            if tr[2] < 20:
                return None
            if tr[0] < 0:
                expr = expr["a"] if expr.get("op") == "neg" else {"op": "neg", "a": expr}
                V = -V
                tr = (-tr[0], -tr[1], tr[2])
            return {"expr": expr, "V": V, "train_ic": tr[0], "train_t": tr[1]}

        population, seen = [], set()

        def _add(expr):
            sig = json.dumps(expr, sort_keys=True)
            if sig in seen:
                return
            seen.add(sig)
            sc = _score(expr)
            if sc is not None:
                sc["signature"] = json.dumps(sc["expr"], sort_keys=True)
                if any(p["signature"] == sc["signature"] for p in population):
                    return
                population.append(sc)

        for _ in range(32):
            _add(_random_expression(rng))
        population.sort(key=lambda x: x["train_t"], reverse=True)
        for parent in list(population[:8]):
            for _ in range(2):
                _add(_mutate_expression(parent["expr"], rng))
        evaluated = len(seen)

        min_t = SAFETY_CONSTITUTION["research_min_train_tstat"]
        min_oos = SAFETY_CONSTITUTION["research_min_oos_tstat"]
        max_corr = SAFETY_CONSTITUTION["research_max_abs_corr"]
        passed_train = [p for p in population if p["train_t"] > min_t]
        discoveries = []
        known = {row["signature"] for row in existing}
        for cand in sorted(passed_train, key=lambda x: x["train_t"], reverse=True)[:6]:
            if cand["signature"] in known:
                continue
            corrs = [abs(_pooled_corr(cand["V"], b)) for b in base.values()]
            corrs += [abs(_pooled_corr(cand["V"], v)) for v in lib_vals.values()]
            mc = max(corrs) if corrs else 0.0
            if mc >= max_corr:
                continue
            oos = _ic_stats(_rank_ic_series(cand["V"], fp["fwd5"], test_dates))
            if oos[0] <= 0 or oos[1] < min_oos:
                continue
            now = _now_iso()
            self.store.execute(
                "INSERT INTO si_research_factors (signature, expr_json, display, status, created_utc, updated_utc, "
                "train_ic, train_t, oos_ic, oos_t, fwd_ic, max_corr, weight, pass_streak, fail_streak, cycles) "
                "VALUES (?, ?, ?, 'CANDIDATE', ?, ?, ?, ?, ?, ?, 0, ?, 0, 0, 0, 1)",
                (cand["signature"], json.dumps(cand["expr"]), expression_to_text(cand["expr"]), now, now,
                 _r(cand["train_ic"]), _r(cand["train_t"], 2), _r(oos[0]), _r(oos[1], 2), _r(mc, 3)),
            )
            lib_vals[cand["signature"]] = cand["V"]
            known.add(cand["signature"])
            discoveries.append(expression_to_text(cand["expr"]))

        # Lifecycle: forward re-validation on the most recent window
        recent = valid_t[-40:]
        promotions, retirements = [], []
        live_weight = sum(float(r["weight"]) for r in existing if r["status"] == "LIVE")
        for row in existing:
            V = lib_vals.get(row["signature"])
            if V is None:
                continue
            fwd = _ic_stats(_rank_ic_series(V, fp["fwd5"], recent))
            ok = fwd[0] > 0 and fwd[1] >= 1.0
            ps = int(row["pass_streak"]) + 1 if ok else 0
            fs = 0 if ok else int(row["fail_streak"]) + 1
            status, weight = row["status"], float(row["weight"])
            if status == "CANDIDATE" and ps >= 1:
                status = "SHADOW"
                promotions.append(f"{row['display']} → SHADOW")
            elif status == "SHADOW" and ps >= 3:
                w_new = round(SAFETY_CONSTITUTION["max_research_live_weight_each"] * float(np.clip(float(row["oos_t"]) / 3.0, 0.4, 1.0)), 4)
                if live_weight + w_new <= SAFETY_CONSTITUTION["max_research_live_weight_total"] + 1e-9:
                    status, weight = "LIVE", w_new
                    live_weight += w_new
                    promotions.append(f"{row['display']} → LIVE ({w_new:.3f})")
            if fs >= 2 and status in ("CANDIDATE", "SHADOW", "LIVE"):
                if status == "LIVE":
                    live_weight -= weight
                status, weight = "RETIRED", 0.0
                retirements.append(row["display"])
            self.store.execute(
                "UPDATE si_research_factors SET status = ?, weight = ?, pass_streak = ?, fail_streak = ?, fwd_ic = ?, "
                "cycles = cycles + 1, updated_utc = ? WHERE signature = ?",
                (status, weight, ps, fs, _r(fwd[0]), _now_iso(), row["signature"]),
            )
        return {
            "expressions_evaluated": evaluated,
            "passed_train_t_hurdle": len(passed_train),
            "new_candidates": discoveries,
            "promotions": promotions,
            "retirements": retirements,
            "live_research_weight_total": _r(live_weight, 4),
            "seed": int(seed),
            "top_train_ideas": [
                {"expression": expression_to_text(p["expr"]), "train_ic": _r(p["train_ic"]), "train_t": _r(p["train_t"], 2)}
                for p in population[:5]
            ],
        }

    # ---------- orchestration ----------

    @staticmethod
    def _firewall_snapshot() -> dict:
        try:
            from src_python.production_firewall_v12 import FIREWALL_V12
            return {
                "max_order_notional": FIREWALL_V12.max_order_notional,
                "max_symbol_weight_pct": FIREWALL_V12.max_symbol_weight_pct,
                "price_collar_pct": FIREWALL_V12.price_collar_pct,
                "max_orders_per_min": FIREWALL_V12.max_orders_per_min,
                "kill_switch_tripped": FIREWALL_V12.kill_switch_tripped,
            }
        except Exception:
            return {}

    def _next_version(self) -> int:
        rows = self.store.query("SELECT MAX(version) AS v FROM si_generations")
        return int(rows[0]["v"] or 1) + 1 if rows else 2

    def run_cycle(self, prefer_live: bool = True, trigger: str = "manual") -> dict:
        if not self._lock.acquire(blocking=False):
            return {"status": "ALREADY_RUNNING", "message": "A self-improvement cycle is already in progress."}
        self._running = True
        t_start = time.time()
        started = _now_iso()
        fw_before = self._firewall_snapshot()
        try:
            panel = self._build_panel(prefer_live)
            close = panel["close"]
            fp = compute_factor_panel(close, panel["high"], panel["low"], panel["volume"])
            T = panel["T"]
            t0 = 105
            usable = list(range(t0, T - 6))
            if len(usable) < 80:
                raise RuntimeError("panel too short for purged walk-forward evaluation")
            split = int(len(usable) * 0.62)
            embargo = 5
            train_dates = usable[: max(10, split - embargo)]
            test_dates = usable[split:]
            test_daily = [t for t in range(usable[split], T - 1)]

            # Drift monitor triggers relaxed promotion margin
            drift = {}
            try:
                from src_python.production_firewall_v12 import compute_model_drift_monitor
                drift = compute_model_drift_monitor("SPY", prefer_live=prefer_live)
            except Exception:
                drift = {}
            drift_triggered = bool(drift.get("canary_gate") == "RETRAIN_REQUIRED" or float(drift.get("max_psi", 0.0) or 0.0) > 0.20)

            # Pillar 1 — learn challenger weights
            learned_w, learn_diag = self._learn_factor_weights(fp, train_dates)
            champ_row = self.store.query("SELECT * FROM si_generations WHERE is_champion = 1 ORDER BY version DESC LIMIT 1")[0]
            champ_params = json.loads(champ_row["params_json"])
            champ_w = champ_params.get("alpha_weights") or PRIOR_ALPHA_WEIGHTS

            challengers = {
                "online_hedge_ridge": learned_w,
                "momentum_tilt": self._tilted("momentum"),
                "reversion_tilt": self._tilted("mean_reversion"),
                "volatility_tilt": self._tilted("volatility"),
            }
            n_trials = len(challengers) + 1
            champ_perf = self._evaluate_weights(fp, champ_w, test_daily, n_trials)
            chall_perf = {k: self._evaluate_weights(fp, w, test_daily, n_trials) for k, w in challengers.items()}
            best_name = max(chall_perf, key=lambda k: (chall_perf[k]["sharpe"], -chall_perf[k]["brier"]))
            best_perf = chall_perf[best_name]

            margin = SAFETY_CONSTITUTION["drift_promotion_sharpe_margin"] if drift_triggered else SAFETY_CONSTITUTION["promotion_sharpe_margin"]
            gate = {
                "min_oos_days": best_perf["n"] >= SAFETY_CONSTITUTION["min_oos_days_for_promotion"],
                "sharpe_beats_champion": best_perf["sharpe"] >= champ_perf["sharpe"] + margin,
                "brier_not_worse": best_perf["brier"] <= champ_perf["brier"] + SAFETY_CONSTITUTION["promotion_max_brier_degradation"],
                "deflated_sharpe_floor": best_perf["deflated_sharpe"] >= SAFETY_CONSTITUTION["min_challenger_deflated_sharpe"],
            }
            promote = all(gate.values())

            def _cio_scales(w: dict) -> dict:
                lo, hi = SAFETY_CONSTITUTION["cio_edge_scale_bounds"]
                tr = float(np.mean([w[rg]["momentum"] / PRIOR_ALPHA_WEIGHTS[rg]["momentum"] for rg in ALPHA_REGIMES]))
                vo = float(np.mean([w[rg]["volatility"] / PRIOR_ALPHA_WEIGHTS[rg]["volatility"] for rg in ALPHA_REGIMES]))
                return {"trend": _r(np.clip(tr, lo, hi), 3), "volatility": _r(np.clip(vo, lo, hi), 3)}

            version = self._next_version()
            chall_w = challengers[best_name]
            params = {"alpha_weights": chall_w, "cio_edge_scales": _cio_scales(chall_w), "learner": best_name}
            metrics = {
                "champion": champ_perf,
                "challenger": best_perf,
                "challenger_name": best_name,
                "all_challengers": chall_perf,
                "promotion_gate": gate,
                "sharpe_margin_required": margin,
                "drift_triggered": drift_triggered,
                "data_mode": panel["data_mode"],
            }
            if promote:
                self.store.execute("UPDATE si_generations SET is_champion = 0, status = CASE WHEN status = 'CHAMPION' THEN 'RETIRED_CHAMPION' ELSE status END WHERE is_champion = 1")
                status, is_ch = "CHAMPION", 1
                note = f"Promoted {best_name}: OOS Sharpe {best_perf['sharpe']} vs {champ_perf['sharpe']}"
            else:
                status, is_ch = "REJECTED", 0
                failed = [k for k, v in gate.items() if not v]
                note = f"Champion retained ({best_name} failed: {', '.join(failed)})"
            self.store.execute(
                "INSERT INTO si_generations (version, created_utc, parent_version, status, is_champion, params_json, metrics_json, note) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (version, _now_iso(), int(champ_row["version"]), status, is_ch, json.dumps(params), json.dumps(metrics), note),
            )

            # Auto-rollback guard on the post-promotion champion (recent 30 sessions vs its parent)
            auto_rollback = None
            cur = self.store.query("SELECT * FROM si_generations WHERE is_champion = 1 ORDER BY version DESC LIMIT 1")[0]
            if int(cur["parent_version"]) > 0 and not promote:
                parent = self.store.query("SELECT * FROM si_generations WHERE version = ?", (int(cur["parent_version"]),))
                if parent:
                    recent = test_daily[-30:]
                    cur_perf = self._evaluate_weights(fp, json.loads(cur["params_json"])["alpha_weights"], recent, 2)
                    par_perf = self._evaluate_weights(fp, json.loads(parent[0]["params_json"])["alpha_weights"], recent, 2)
                    breach = (
                        (cur_perf["sharpe"] < par_perf["sharpe"] - SAFETY_CONSTITUTION["rollback_sharpe_drop"] and cur_perf["sharpe"] < 0)
                        or cur_perf["brier"] > par_perf["brier"] + SAFETY_CONSTITUTION["rollback_brier_spike"]
                    )
                    if breach:
                        self._set_champion(int(parent[0]["version"]), reason="AUTO_ROLLBACK")
                        auto_rollback = {
                            "from_version": int(cur["version"]),
                            "to_version": int(parent[0]["version"]),
                            "recent_sharpe": cur_perf["sharpe"],
                            "parent_recent_sharpe": par_perf["sharpe"],
                        }

            # Pillar 2 — regime option policy
            active_w = json.loads(self.store.query("SELECT params_json FROM si_generations WHERE is_champion = 1 ORDER BY version DESC LIMIT 1")[0]["params_json"])["alpha_weights"]
            comp = self._composite(fp, active_w)
            policy = self._learn_option_policy(fp, comp, close, usable)
            cycle_rows = self.store.query("SELECT MAX(id) AS m FROM si_cycles")
            cycle_id = int(cycle_rows[0]["m"] or 0) + 1 if cycle_rows else 1
            for rg, pol in policy.items():
                self.store.execute(
                    "INSERT INTO si_option_policy (created_utc, cycle_id, regime, target_abs_delta, target_dte, structure, "
                    "best_ev_roi_pct, default_ev_roi_pct, n_samples, t_stat, adopted) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (_now_iso(), cycle_id, rg, pol["target_abs_delta"], pol["target_dte"], pol["structure"],
                     pol.get("best_ev_roi_pct", 0.0), pol.get("default_ev_roi_pct", 0.0), pol["n_samples"],
                     pol.get("t_stat", 0.0), 1 if pol["adopted"] else 0),
                )

            # Pillar 4 — ACI + TCA
            aci = self._run_aci(fp, close, usable)
            self.store.execute(
                "INSERT INTO si_conformal_state (created_utc, alpha_t, coverage, multiplier, n_dates, history_json) VALUES (?, ?, ?, ?, ?, ?)",
                (_now_iso(), aci["alpha_t"], aci["realized_coverage_60d"], aci["band_multiplier"], aci["n_dates"], json.dumps(aci["coverage_history"])),
            )
            oms_ingested = self._ingest_oms_slippage()

            # Pillar 5b — research agent
            prims = compute_research_primitives(close, panel["high"], panel["low"], panel["volume"])
            seed = int(datetime.now(timezone.utc).strftime("%Y%m%d")) * 10 + version % 10
            research = self._run_research_agent(prims, fp, train_dates, test_dates, seed)

            # Market regime for option policy routing
            market_regime = "TRANSITION"
            try:
                from src_python.hmm_conformal_deephedge import fit_3state_gaussian_hmm
                market_regime = str(fit_3state_gaussian_hmm("SPY", prefer_live=prefer_live).get("current_regime", "TRANSITION"))
            except Exception:
                last_codes = fp["market_regime"][:, T - 1]
                market_regime = MARKET_REGIMES[int(np.median(last_codes))]
            if market_regime not in MARKET_REGIMES:
                market_regime = "TRANSITION"

            fw_after = self._firewall_snapshot()
            summary = {
                "cycle_id": cycle_id,
                "trigger": trigger,
                "generation_version": version,
                "promoted": promote,
                "auto_rollback": auto_rollback,
                "market_regime": market_regime,
                "data_mode": panel["data_mode"],
                "symbols_in_panel": len(panel["symbols"]),
                "sessions_in_panel": int(T),
                "train_sessions": len(train_dates),
                "oos_sessions": len(test_daily),
                "drift_monitor": {k: drift.get(k) for k in ("max_psi", "rolling_ic_5d", "brier_score", "canary_gate")} if drift else {},
                "drift_triggered": drift_triggered,
                "champion_oos": champ_perf,
                "challenger_oos": best_perf,
                "challenger_name": best_name,
                "promotion_gate": gate,
                "factor_learning": learn_diag,
                "option_policy": {rg: {k: v for k, v in p.items() if k != "grid"} for rg, p in policy.items()},
                "conformal": aci,
                "tca_oms_fills_ingested": oms_ingested,
                "research": research,
                "constitution_intact": fw_before == fw_after,
                "duration_s": round(time.time() - t_start, 2),
            }
            self.store.execute(
                "INSERT INTO si_cycles (started_utc, finished_utc, trigger_source, data_mode, duration_s, summary_json) VALUES (?, ?, ?, ?, ?, ?)",
                (started, _now_iso(), trigger, panel["data_mode"], summary["duration_s"], json.dumps(summary, default=float)),
            )
            self._refresh_active()
            self._last_cycle_summary = summary
            return {"status": "COMPLETED", **summary}
        except Exception as exc:
            return {"status": "FAILED", "error": str(exc)[:300], "duration_s": round(time.time() - t_start, 2)}
        finally:
            self._running = False
            self._lock.release()

    def _set_champion(self, version: int, reason: str = "MANUAL_ROLLBACK") -> bool:
        rows = self.store.query("SELECT version FROM si_generations WHERE version = ?", (int(version),))
        if not rows:
            return False
        self.store.execute("UPDATE si_generations SET is_champion = 0, status = CASE WHEN status = 'CHAMPION' THEN 'ROLLED_BACK' ELSE status END WHERE is_champion = 1")
        self.store.execute(
            "UPDATE si_generations SET is_champion = 1, status = 'CHAMPION', note = ? WHERE version = ?",
            (f"Reinstated via {reason} at {_now_iso()}", int(version)),
        )
        self._refresh_active()
        return True

    def rollback_to_generation(self, version: int) -> dict:
        before = self._active.get("champion_version")
        ok = self._set_champion(int(version), reason="MANUAL_ROLLBACK")
        if not ok:
            return {"status": "NOT_FOUND", "message": f"Generation v{int(version)} does not exist."}
        return {"status": "ROLLED_BACK", "from_version": before, "champion_version": int(version)}

    @staticmethod
    def next_scheduled_run_et() -> str:
        from zoneinfo import ZoneInfo
        et = ZoneInfo("America/New_York")
        now = datetime.now(et)
        hh, mm = (int(x) for x in _ET_CYCLE_HHMM.split(":"))
        cand = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if cand <= now:
            cand += timedelta(days=1)
        while cand.weekday() >= 5:
            cand += timedelta(days=1)
        return cand.strftime("%Y-%m-%d %H:%M ET")

    def get_history(self, limit: int = 30) -> list[dict]:
        rows = self.store.query("SELECT * FROM si_generations ORDER BY version DESC LIMIT ?", (int(limit),))
        out = []
        for r in rows:
            m = json.loads(r["metrics_json"] or "{}")
            out.append({
                "version": int(r["version"]),
                "created_utc": r["created_utc"],
                "parent_version": int(r["parent_version"]),
                "status": r["status"],
                "is_champion": bool(r["is_champion"]),
                "learner": json.loads(r["params_json"]).get("learner", ""),
                "challenger_sharpe": (m.get("challenger") or {}).get("sharpe"),
                "champion_sharpe": (m.get("champion") or {}).get("sharpe"),
                "challenger_brier": (m.get("challenger") or {}).get("brier"),
                "champion_brier": (m.get("champion") or {}).get("brier"),
                "deflated_sharpe": (m.get("challenger") or {}).get("deflated_sharpe"),
                "note": r["note"],
            })
        return out

    def get_research_library(self, limit: int = 60) -> dict:
        rows = self.store.query(
            "SELECT * FROM si_research_factors ORDER BY CASE status WHEN 'LIVE' THEN 0 WHEN 'SHADOW' THEN 1 "
            "WHEN 'CANDIDATE' THEN 2 ELSE 3 END, oos_t DESC LIMIT ?",
            (int(limit),),
        )
        items = [{
            "expression": r["display"],
            "status": r["status"],
            "train_ic": r["train_ic"],
            "train_t": r["train_t"],
            "oos_ic": r["oos_ic"],
            "oos_t": r["oos_t"],
            "forward_ic": r["fwd_ic"],
            "max_abs_corr": r["max_corr"],
            "weight": r["weight"],
            "pass_streak": r["pass_streak"],
            "cycles": r["cycles"],
            "created_utc": r["created_utc"],
        } for r in rows]
        counts = {s: sum(1 for i in items if i["status"] == s) for s in ("CANDIDATE", "SHADOW", "LIVE", "RETIRED")}
        return {"factors": items, "counts": counts, "grammar": {
            "primitives": list(PRIMITIVE_NAMES),
            "operators": ["z() rolling 42-session z-score", "negate", "sign", "+", "−", "×"],
            "gates": {
                "train_t_stat": f"> {SAFETY_CONSTITUTION['research_min_train_tstat']}",
                "oos_t_stat": f">= {SAFETY_CONSTITUTION['research_min_oos_tstat']}",
                "max_abs_corr_vs_existing": f"< {SAFETY_CONSTITUTION['research_max_abs_corr']}",
                "live_weight_cap_total": SAFETY_CONSTITUTION["max_research_live_weight_total"],
            },
        }}

    def get_status(self) -> dict:
        champ = self.store.query("SELECT * FROM si_generations WHERE is_champion = 1 ORDER BY version DESC LIMIT 1")
        champ = champ[0] if champ else None
        last = self.store.query("SELECT * FROM si_cycles ORDER BY id DESC LIMIT 1")
        last_summary = json.loads(last[0]["summary_json"]) if last else None
        n_gen = self.store.query("SELECT COUNT(*) AS n FROM si_generations")[0]["n"]
        n_cycles = self.store.query("SELECT COUNT(*) AS n FROM si_cycles")[0]["n"]
        weights_table = []
        for rg in ALPHA_REGIMES:
            learned = self.get_alpha_weights(rg)
            for f in FACTORS:
                p = PRIOR_ALPHA_WEIGHTS[rg][f]
                weights_table.append({
                    "regime": rg,
                    "factor": f,
                    "prior": p,
                    "active": round(learned[f], 4),
                    "delta_pct": round((learned[f] / p - 1.0) * 100.0, 1),
                })
        conf = self.store.query("SELECT * FROM si_conformal_state ORDER BY id DESC LIMIT 1")
        tca = self._active.get("tca") or {}
        tca_top = sorted(
            [{"symbol": k, **v} for k, v in tca.items()], key=lambda x: x["penalty_pts"], reverse=True
        )[:12]
        lib = self.get_research_library(limit=40)
        return {
            "engine": "Autonomous Self-Improving Quant Engine",
            "backend": self.store.backend,
            "is_running": self._running,
            "champion_version": int(champ["version"]) if champ else 1,
            "champion_learner": json.loads(champ["params_json"]).get("learner", "FACTORY_PRIOR") if champ else "FACTORY_PRIOR",
            "champion_since_utc": champ["created_utc"] if champ else None,
            "generations_total": int(n_gen),
            "cycles_total": int(n_cycles),
            "next_scheduled_run": self.next_scheduled_run_et(),
            "schedule": f"Weekdays {_ET_CYCLE_HHMM} ET (post-close Evolution Cycle)",
            "market_regime": self._active.get("market_regime", "TRANSITION"),
            "active_option_policy": self.get_option_policy(),
            "option_policy_by_regime": {rg: self.get_option_policy(rg) for rg in MARKET_REGIMES},
            "conformal_band_multiplier": self.get_conformal_band_multiplier(),
            "conformal_state": {
                "alpha_t": conf[0]["alpha_t"],
                "realized_coverage_60d": conf[0]["coverage"],
                "target_coverage": 0.90,
                "history": json.loads(conf[0]["history_json"]),
            } if conf else {"alpha_t": 0.10, "realized_coverage_60d": None, "target_coverage": 0.90, "history": []},
            "cio_edge_scales": self.get_cio_edge_scales(),
            "alpha_weights_table": weights_table,
            "tca_penalties": tca_top,
            "research_counts": lib["counts"],
            "research_live_factors": [f for f in lib["factors"] if f["status"] == "LIVE"],
            "last_cycle": last_summary,
            "history": self.get_history(limit=15),
            "safety_constitution": SAFETY_CONSTITUTION,
            "firewall_limits_snapshot": self._firewall_snapshot(),
            "disclaimer": (
                "Self-improvement adjusts bounded parameters and research factors through statistical gates with "
                "versioning and rollback. It does not rewrite code, and no model guarantees future returns."
            ),
        }


SELF_IMPROVER = SelfImprovingQuantEngine()


def run_self_improvement_cycle(prefer_live: bool = True, trigger: str = "manual") -> dict:
    return SELF_IMPROVER.run_cycle(prefer_live=prefer_live, trigger=trigger)


def get_self_improvement_status() -> dict:
    return SELF_IMPROVER.get_status()


def rollback_to_generation(version: int) -> dict:
    return SELF_IMPROVER.rollback_to_generation(version)
