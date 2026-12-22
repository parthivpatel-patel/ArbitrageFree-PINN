"""
v12.0 Capstone — Production Pre-Trade Risk Firewall, MLOps Drift Monitor,
Interactive Multi-Leg Options Strategy Builder & One-Click Institutional Research Tearsheet.
"""

from collections import deque
from datetime import datetime, timezone
import html
import math
import time
import numpy as np
from scipy.stats import norm, spearmanr

import quant_math
from src_python.altdata_portfolio_v11 import analyze_sec_altdata_and_uoa
from src_python.derivatives_v10 import compute_essvi_and_bates_svj
from src_python.institutional_ml_v8 import compute_triple_barrier_meta_labeling, run_cpcv_dsr_pbo
from src_python.live_market_data import MARKET_DATA_HUB
from src_python.microstructure_v9 import compute_vpin_kyle_and_hawkes


# ── 1. UNBYPASSABLE PRE-TRADE RISK FIREWALL & KILL-SWITCH ────────────────────

class PreTradeRiskFirewall:
    """
    Synchronous pre-trade risk validator enforcing 5 institutional hard limits:
      1. Global Kill-Switch lock
      2. Fat-finger price collar (±3% vs live reference price)
      3. Max single-order notional ($100k default)
      4. Max single-symbol concentration (15% of NAV)
      5. Order rate limiter (max 12 orders / 60s)
    """

    def __init__(
        self,
        max_order_notional: float = 100_000.0,
        max_symbol_weight_pct: float = 15.0,
        price_collar_pct: float = 3.0,
        max_orders_per_min: int = 12,
    ):
        self.max_order_notional = float(max_order_notional)
        self.max_symbol_weight_pct = float(max_symbol_weight_pct)
        self.price_collar_pct = float(price_collar_pct)
        self.max_orders_per_min = int(max_orders_per_min)
        self.kill_switch_tripped = False
        self._recent_timestamps: deque[float] = deque(maxlen=200)
        self._audit_log: deque[dict] = deque(maxlen=50)

    def validate_order(
        self,
        symbol: str,
        side: str,
        qty: int,
        limit_price: float,
        ref_price: float,
        nav: float = 1_000_000.0,
    ) -> dict:
        now = time.time()
        sym = symbol.strip().upper()
        notional = abs(float(qty) * float(limit_price))
        weight_pct = (notional / max(1.0, float(nav))) * 100.0
        dev_pct = abs(float(limit_price) - float(ref_price)) / max(1e-6, float(ref_price)) * 100.0

        # Prune timestamps older than 60s
        while self._recent_timestamps and (now - self._recent_timestamps[0]) > 60.0:
            self._recent_timestamps.popleft()

        checks = [
            {
                "rule": "KILL_SWITCH_LOCK",
                "passed": not self.kill_switch_tripped,
                "detail": "ARMED_OK" if not self.kill_switch_tripped else "GLOBAL_KILL_SWITCH_TRIPPED",
            },
            {
                "rule": "FAT_FINGER_COLLAR",
                "passed": dev_pct <= self.price_collar_pct,
                "detail": f"Δ={dev_pct:.2f}% (limit ±{self.price_collar_pct:.1f}%)",
            },
            {
                "rule": "MAX_ORDER_NOTIONAL",
                "passed": notional <= self.max_order_notional,
                "detail": f"${notional:,.0f} (limit ${self.max_order_notional:,.0f})",
            },
            {
                "rule": "MAX_SYMBOL_CONCENTRATION",
                "passed": weight_pct <= self.max_symbol_weight_pct,
                "detail": f"{weight_pct:.2f}% NAV (limit {self.max_symbol_weight_pct:.1f}%)",
            },
            {
                "rule": "ORDER_RATE_LIMITER",
                "passed": len(self._recent_timestamps) < self.max_orders_per_min,
                "detail": f"{len(self._recent_timestamps)}/{self.max_orders_per_min} orders/min",
            },
        ]

        approved = all(c["passed"] for c in checks)
        if approved:
            self._recent_timestamps.append(now)

        failed_rules = [c["rule"] for c in checks if not c["passed"]]
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "symbol": sym,
            "side": side.upper(),
            "qty": int(qty),
            "limit_price": round(float(limit_price), 2),
            "notional_usd": round(notional, 2),
            "decision": "APPROVED" if approved else "REJECTED",
            "failed_rules": failed_rules,
            "checks": checks,
        }
        self._audit_log.appendleft(record)
        return record

    def get_status(self) -> dict:
        return {
            "kill_switch_tripped": self.kill_switch_tripped,
            "limits": {
                "max_order_notional_usd": self.max_order_notional,
                "max_symbol_weight_pct": self.max_symbol_weight_pct,
                "price_collar_pct": self.price_collar_pct,
                "max_orders_per_min": self.max_orders_per_min,
            },
            "recent_audit_log": list(self._audit_log)[:15],
        }


FIREWALL_V12 = PreTradeRiskFirewall()


# ── 2. MLOPS MODEL DRIFT & FEATURE HEALTH MONITOR (PSI, IC, BRIER) ──────────

def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 8) -> float:
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_cnt = np.histogram(expected, bins=edges)[0].astype(np.float64)
    a_cnt = np.histogram(actual, bins=edges)[0].astype(np.float64)
    e_pct = np.clip(e_cnt / max(1.0, np.sum(e_cnt)), 1e-4, 1.0)
    a_pct = np.clip(a_cnt / max(1.0, np.sum(a_cnt)), 1e-4, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def compute_model_drift_monitor(symbol: str = "SPY", prefer_live: bool = True) -> dict:
    """
    Monitors live feature & prediction stability:
      - Population Stability Index (PSI) on return & rolling-vol distributions (recent 45d vs baseline).
      - Rolling Live Information Coefficient (Spearman rank IC of 10d signal vs 5d forward return).
      - Brier Calibration Score & Automated Canary Gate (LIVE_PROMOTED / SHADOW_WATCH / RETRAIN_REQUIRED).
    """
    sym = symbol.strip().upper()
    MARKET_DATA_HUB.prefer_live = prefer_live
    data = MARKET_DATA_HUB.get_ohlcv(sym, n_days=260)
    close = np.asarray(data["close"], dtype=np.float64)
    rets = np.diff(np.log(np.maximum(close, 1e-6)))

    split = max(60, len(rets) - 45)
    base_r, recent_r = rets[:split], rets[split:]
    psi_ret = _compute_psi(base_r, recent_r)

    vol_series = np.array([float(np.std(rets[max(0, i - 10) : i + 1])) for i in range(10, len(rets))])
    v_split = max(40, len(vol_series) - 45)
    psi_vol = _compute_psi(vol_series[:v_split], vol_series[v_split:])
    max_psi = max(psi_ret, psi_vol)

    # Rolling 5d forward Information Coefficient & Brier score over recent 60 bars
    sigs, fwd5, probs, outcomes = [], [], [], []
    for i in range(max(20, len(close) - 65), len(close) - 5):
        mom = float(np.log(close[i] / close[i - 10]))
        vol = max(0.005, float(np.std(rets[i - 20 : i])))
        z = np.clip(mom / (vol * math.sqrt(10.0)), -3.0, 3.0)
        p_up = 1.0 / (1.0 + math.exp(-z))
        r5 = float(np.log(close[i + 5] / close[i]))
        sigs.append(z)
        fwd5.append(r5)
        probs.append(p_up)
        outcomes.append(1.0 if r5 > 0 else 0.0)

    ic = float(spearmanr(sigs, fwd5).statistic) if len(sigs) >= 10 else 0.0
    if math.isnan(ic):
        ic = 0.0
    brier = float(np.mean((np.array(probs) - np.array(outcomes)) ** 2)) if probs else 0.25

    psi_status = "STABLE" if max_psi < 0.15 else ("MODERATE_SHIFT" if max_psi < 0.30 else "DRIFT_ALERT")
    canary_gate = (
        "RETRAIN_REQUIRED" if (max_psi >= 0.30 or brier > 0.32)
        else ("SHADOW_WATCH" if (max_psi >= 0.15 or ic < 0.0) else "LIVE_PROMOTED")
    )

    return {
        "symbol": sym,
        "psi_returns": round(psi_ret, 4),
        "psi_volatility": round(psi_vol, 4),
        "max_psi": round(max_psi, 4),
        "psi_status": psi_status,
        "rolling_ic_5d": round(ic, 4),
        "brier_score": round(brier, 4),
        "canary_gate": canary_gate,
    }


# ── 3. INTERACTIVE MULTI-LEG OPTIONS STRATEGY BUILDER (C++17 GREEKS + PoP) ──

def evaluate_multileg_strategy(
    symbol: str = "SPY",
    preset: str = "IRON_CONDOR",
    spot: float | None = None,
    iv: float = 0.22,
    days_to_exp: int = 30,
    rate: float = 0.0415,
    custom_legs: list[dict] | None = None,
) -> dict:
    """
    Builds and prices any multi-leg options structure using C++17 quant_math Greeks:
      - Presets: IRON_CONDOR, BULL_CALL_SPREAD, LONG_STRADDLE, LONG_STRANGLE, IRON_BUTTERFLY
      - Computes exact Net Debit/Credit, Net 6 Greeks (Delta, Gamma, Vega, Theta, Vanna, Volga),
        Max Profit, Max Loss, Breakevens, Log-Normal Probability of Profit (PoP),
        and Expiry vs. T+0 P&L Payoff Curves.
    """
    sym = symbol.strip().upper()
    if spot is None or spot <= 0:
        ohlcv = MARKET_DATA_HUB.get_ohlcv(sym, n_days=30)
        spot = float(ohlcv["close"][-1])

    T = max(1.0 / 365.0, float(days_to_exp) / 365.0)
    preset_u = preset.strip().upper()

    def _r(x):
        return round(x, 1 if spot >= 20 else 2)

    if custom_legs:
        legs = custom_legs
    elif preset_u == "BULL_CALL_SPREAD":
        legs = [
            {"type": "call", "side": "long", "strike": _r(spot * 0.99), "qty": 1},
            {"type": "call", "side": "short", "strike": _r(spot * 1.05), "qty": 1},
        ]
    elif preset_u == "LONG_STRADDLE":
        legs = [
            {"type": "call", "side": "long", "strike": _r(spot), "qty": 1},
            {"type": "put", "side": "long", "strike": _r(spot), "qty": 1},
        ]
    elif preset_u == "LONG_STRANGLE":
        legs = [
            {"type": "call", "side": "long", "strike": _r(spot * 1.04), "qty": 1},
            {"type": "put", "side": "long", "strike": _r(spot * 0.96), "qty": 1},
        ]
    elif preset_u == "IRON_BUTTERFLY":
        legs = [
            {"type": "put", "side": "long", "strike": _r(spot * 0.93), "qty": 1},
            {"type": "put", "side": "short", "strike": _r(spot), "qty": 1},
            {"type": "call", "side": "short", "strike": _r(spot), "qty": 1},
            {"type": "call", "side": "long", "strike": _r(spot * 1.07), "qty": 1},
        ]
    else:  # IRON_CONDOR
        legs = [
            {"type": "put", "side": "long", "strike": _r(spot * 0.91), "qty": 1},
            {"type": "put", "side": "short", "strike": _r(spot * 0.95), "qty": 1},
            {"type": "call", "side": "short", "strike": _r(spot * 1.05), "qty": 1},
            {"type": "call", "side": "long", "strike": _r(spot * 1.09), "qty": 1},
        ]

    cpp = quant_math.AnalyticalPricingEngine()
    net_cost = 0.0
    net_greeks = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "vanna": 0.0, "volga": 0.0}
    leg_details = []

    for leg in legs:
        is_call = str(leg["type"]).lower() == "call"
        sign = 1.0 if str(leg["side"]).lower() == "long" else -1.0
        qty = int(leg.get("qty", 1))
        K = float(leg["strike"])
        g = cpp.black_scholes_greeks(spot, K, T, rate, iv, is_call)
        net_cost += sign * qty * g.price
        net_greeks["delta"] += sign * qty * g.delta
        net_greeks["gamma"] += sign * qty * g.gamma
        net_greeks["vega"] += sign * qty * g.vega
        net_greeks["theta"] += sign * qty * g.theta
        net_greeks["vanna"] += sign * qty * g.vanna
        net_greeks["volga"] += sign * qty * g.volga
        leg_details.append({
            "side": str(leg["side"]).upper(),
            "type": "CALL" if is_call else "PUT",
            "strike": round(K, 2),
            "qty": qty,
            "leg_price": round(g.price, 3),
            "delta": round(sign * qty * g.delta, 3),
        })

    # Payoff curves across S_T in [0.78*S, 1.22*S] (per 100-share contract multiplier)
    grid = np.linspace(spot * 0.78, spot * 1.22, 65)
    exp_pnl = []
    t0_pnl = []
    T_mid = max(1e-4, T * 0.5)
    for s_val in grid:
        ep = -net_cost
        tp = -net_cost
        for leg in legs:
            is_call = str(leg["type"]).lower() == "call"
            sign = 1.0 if str(leg["side"]).lower() == "long" else -1.0
            qty = int(leg.get("qty", 1))
            K = float(leg["strike"])
            intrinsic = max(0.0, s_val - K) if is_call else max(0.0, K - s_val)
            ep += sign * qty * intrinsic
            mid_p = cpp.black_scholes_call(float(s_val), K, T_mid, rate, iv) if is_call else cpp.black_scholes_put(float(s_val), K, T_mid, rate, iv)
            tp += sign * qty * mid_p
        exp_pnl.append(round(ep * 100.0, 2))
        t0_pnl.append(round(tp * 100.0, 2))

    # Log-normal risk-neutral Probability of Profit (PoP) via terminal density integration
    mu_ln = math.log(spot) + (rate - 0.5 * iv * iv) * T
    sig_ln = max(1e-5, iv * math.sqrt(T))
    pdf_vals = norm.pdf(np.log(grid), loc=mu_ln, scale=sig_ln) / grid
    pdf_norm = pdf_vals / max(1e-12, float(np.trapezoid(pdf_vals, grid)))
    profit_mask = np.array(exp_pnl) > 0.0
    pop_pct = float(np.trapezoid(pdf_norm * profit_mask, grid) * 100.0)

    # Breakevens (zero crossings)
    breakevens = []
    for i in range(len(grid) - 1):
        if (exp_pnl[i] <= 0 < exp_pnl[i + 1]) or (exp_pnl[i] >= 0 > exp_pnl[i + 1]):
            frac = abs(exp_pnl[i]) / max(1e-8, abs(exp_pnl[i] - exp_pnl[i + 1]))
            breakevens.append(round(float(grid[i] + frac * (grid[i + 1] - grid[i])), 2))

    return {
        "symbol": sym,
        "preset": preset_u,
        "spot": round(spot, 2),
        "days_to_exp": days_to_exp,
        "iv_pct": round(iv * 100.0, 1),
        "net_debit_credit_per_contract": round(net_cost * 100.0, 2),
        "structure_type": "NET_DEBIT" if net_cost >= 0 else "NET_CREDIT",
        "max_profit_usd": round(max(exp_pnl), 2),
        "max_loss_usd": round(min(exp_pnl), 2),
        "prob_of_profit_pct": round(min(99.5, max(0.5, pop_pct)), 1),
        "breakevens": breakevens,
        "net_greeks": {k: round(v, 4) for k, v in net_greeks.items()},
        "legs": leg_details,
        "spot_grid": [round(float(x), 2) for x in grid],
        "expiry_pnl_usd": exp_pnl,
        "midpoint_pnl_usd": t0_pnl,
    }


# ── 4. ONE-CLICK INSTITUTIONAL RESEARCH TEARSHEET (GOLDMAN MARQUEE HTML/PDF) ─

def generate_institutional_tearsheet_html(symbol: str = "SPY", prefer_live: bool = True) -> str:
    """
    Compiles live v8–v12 analytics into a printable Goldman-style Institutional Investment Memo.
    """
    sym = html.escape(symbol.strip().upper())
    ml = compute_triple_barrier_meta_labeling(sym, prefer_live=prefer_live)
    cpcv = run_cpcv_dsr_pbo(sym, prefer_live=prefer_live)
    vh = compute_vpin_kyle_and_hawkes(sym, prefer_live=prefer_live)
    ev = compute_essvi_and_bates_svj(sym, prefer_live=prefer_live)
    alt = analyze_sec_altdata_and_uoa(sym, prefer_live=prefer_live)
    dr = compute_model_drift_monitor(sym, prefer_live=prefer_live)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{sym} — Institutional Quantitative Research Tearsheet | ArbitrageFree</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0B0D11; color: #ECEBE6; margin: 0; padding: 32px; }}
  .sheet {{ max-width: 960px; margin: 0 auto; background: #12151C; border: 1px solid #262B36; padding: 32px 40px; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 2px solid #D4AF37; padding-bottom: 14px; margin-bottom: 24px; }}
  .brand {{ font-size: 11px; letter-spacing: 0.2em; text-transform: uppercase; color: #D4AF37; }}
  h1 {{ margin: 4px 0 0 0; font-size: 28px; font-weight: 600; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 24px; }}
  .card {{ background: #0B0D11; border: 1px solid #222733; padding: 14px; }}
  .lbl {{ font-size: 10px; letter-spacing: 0.14em; color: #8A91A0; text-transform: uppercase; }}
  .val {{ font-size: 18px; font-weight: 600; color: #D4AF37; margin-top: 4px; font-family: monospace; }}
  .sub {{ font-size: 11px; color: #B4BAC6; margin-top: 3px; font-family: monospace; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 12px; font-family: monospace; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #222733; text-align: left; }}
  th {{ color: #8A91A0; font-size: 10px; text-transform: uppercase; }}
  .btn {{ background: #D4AF37; color: #0B0D11; border: none; padding: 8px 16px; font-weight: 700; cursor: pointer; font-size: 12px; }}
  @media print {{ body {{ background: #fff; color: #111; padding: 0; }} .sheet {{ background: #fff; border: none; }} .card {{ background: #f8f8f8; border-color: #ddd; }} .val {{ color: #111; }} .no-print {{ display: none; }} }}
</style>
</head>
<body>
<div class="sheet">
  <div class="hdr">
    <div>
      <div class="brand">ArbitrageFree // Institutional Quantitative Research Memorandum</div>
      <h1>{sym} &mdash; Spot ${ml['spot']}</h1>
    </div>
    <div style="text-align:right">
      <div style="font-family:monospace;font-size:11px;color:#8A91A0;">Generated {ts}</div>
      <button class="btn no-print" style="margin-top:8px" onclick="window.print()">Print / Save PDF</button>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="lbl">Triple-Barrier Meta-Labeling</div>
      <div class="val">{ml['primary_side']} &middot; P(Win) {ml['meta_win_probability_pct']}%</div>
      <div class="sub">Bet Size: {ml['recommended_bet_size_pct']}% &middot; FFD d*={ml['ffd']['optimal_d']}</div>
    </div>
    <div class="card">
      <div class="lbl">CPCV Overfitting Audit</div>
      <div class="val">{cpcv['verdict']}</div>
      <div class="sub">SR {cpcv['observed_sharpe']} &middot; DSR {cpcv['deflated_sharpe_prob_pct']}% &middot; PBO {cpcv['pbo_overfit_prob_pct']}%</div>
    </div>
    <div class="card">
      <div class="lbl">Order-Book Toxicity &amp; Hawkes</div>
      <div class="val">{vh['circuit_breaker']}</div>
      <div class="sub">VPIN {vh['vpin']} &middot; Hawkes &eta;={vh['hawkes']['branching_ratio']} &middot; Kyle {vh['kyle_lambda_bps_per_10m']}bp</div>
    </div>
    <div class="card">
      <div class="lbl">Arbitrage-Free eSSVI Surface</div>
      <div class="val">RMSE {ev['essvi_iv_rmse_pct']}% (0 Arb)</div>
      <div class="sub">&rho;={ev['essvi_params']['rho']} &middot; {ev['source']}</div>
    </div>
    <div class="card">
      <div class="lbl">SEC Filings, NLP &amp; Options Flow</div>
      <div class="val">{alt['unusual_options']['uoa_signal']}</div>
      <div class="sub">Form4(90d): {alt['sec_edgar']['form4_filings_90d']} &middot; LM: {alt['loughran_mcdonald_nlp']['tone']}</div>
    </div>
    <div class="card">
      <div class="lbl">Model Drift &amp; Canary Gate</div>
      <div class="val">{dr['canary_gate']}</div>
      <div class="sub">Max PSI {dr['max_psi']} &middot; IC {dr['rolling_ic_5d']} &middot; Brier {dr['brier_score']}</div>
    </div>
  </div>

  <table>
    <thead><tr><th>Quantitative Pillar</th><th>Metric</th><th>Live Reading</th></tr></thead>
    <tbody>
      <tr><td>Triple-Barrier Targets</td><td>PT / SL Volatility Barriers</td><td>PT +{ml['triple_barrier_pt_pct']}% / SL -{ml['triple_barrier_sl_pct']}%</td></tr>
      <tr><td>Information Entropy</td><td>Predictability Regime</td><td>{ml['cusum_entropy']['predictability_regime']} (H={ml['cusum_entropy']['normalized_entropy']})</td></tr>
      <tr><td>Options Flow</td><td>Put/Call Ratio &amp; Max Vol/OI</td><td>P/C {alt['unusual_options']['put_call_vol_ratio']} &middot; Max Vol/OI {alt['unusual_options']['max_vol_oi_ratio']}x</td></tr>
      <tr><td>Institutional Crowding</td><td>13D/13G Crowding Index</td><td>{alt['sec_edgar']['crowding_score_100']} / 100</td></tr>
    </tbody>
  </table>

  <p style="font-size:10px;color:#6B7280;margin-top:24px;line-height:1.5;">
    <strong>Disclaimer:</strong> Generated automatically by ArbitrageFree Quantitative Terminal for institutional research and risk analytics.
    Historical statistical measures (CPCV, DSR, Meta-Labeling, VPIN, eSSVI) do not guarantee future trading performance.
  </p>
</div>
</body>
</html>"""
