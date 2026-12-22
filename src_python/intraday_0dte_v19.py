"""
v19.5 Intraday 0DTE / 1DTE Dealer Charm, Vanna, Vomma & Speed Desk (Citadel / Jane Street / SpotGamma Standard):
  1. Computes exact analytical C++17 2nd & 3rd-order Greeks (Charm dDelta/dt, Vanna dDelta/dsigma,
     Vomma d2V/dsigma2, Speed dGamma/dS, Color dGamma/dt) across the front 0DTE/1DTE options surface.
  2. Quantifies strike-by-strike Dealer Gamma ($M), Dealer Charm Re-Hedging Flow into 4:00 PM ET Close
     (shares/hour), and Dealer Vanna Flow per -1 vol-point IV crush ($M).
  3. Extracts the live Front ATM Straddle 0DTE Expected-Move Cone (Upper/Lower EM Bands), Call Wall,
     Put Wall, Zero-Gamma Flip, and Max-Charm Pin Magnet.
  4. Fuses Dealer Flows + Intraday 5m VWAP / 15m Opening Range Breakout (ORB) + VPIN/Hawkes Microstructure
     to call out a strict defined-risk 0DTE/1DTE Credit/Debit Spread, 4-Leg Iron Condor, or SKIP.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import math
import numpy as np

import quant_math
from src_python.institutional_feeds import INSTITUTIONAL_FEEDS
from src_python.live_market_data import MARKET_DATA_HUB
from src_python.microstructure_v9 import compute_vpin_kyle_and_hawkes


def _strike_step(spot: float) -> float:
    if spot >= 400:
        return 5.0
    if spot >= 120:
        return 2.5
    if spot >= 40:
        return 1.0
    return 0.5


def analyze_intraday_0dte_and_dealer_flows(
    symbol: str = "SPY",
    capital: float = 100_000.0,
    risk_pct: float = 0.5,
    hours_to_close: float = 3.5,
    prefer_live: bool = True,
) -> dict:
    """
    Full Intraday 0DTE / 1DTE Dealer Charm-Vanna-Gamma Engine & Defined-Risk Play Structurer.
    """
    sym = symbol.strip().upper()
    MARKET_DATA_HUB.prefer_live = prefer_live
    ohlcv = MARKET_DATA_HUB.get_ohlcv(sym, n_days=90)
    closes = np.asarray(ohlcv["close"], dtype=np.float64)
    highs = np.asarray(ohlcv.get("high", closes * 1.008), dtype=np.float64)
    lows = np.asarray(ohlcv.get("low", closes * 0.992), dtype=np.float64)
    spot = float(closes[-1])
    rets = np.diff(np.log(np.maximum(closes, 1e-6)))
    rv_20 = max(0.10, float(np.std(rets[-20:]) * math.sqrt(252.0)))

    # Parkinson high-low range realized vol (captures intraday excursions missed by close-to-close)
    hl_ratios = np.log(np.maximum(highs[-20:], 1e-6) / np.maximum(lows[-20:], 1e-6))
    parkinson_rv = max(0.10, float(math.sqrt(np.mean(hl_ratios ** 2) / (4.0 * math.log(2.0))) * math.sqrt(252.0)))

    rate = 0.0425
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_macro = pool.submit(INSTITUTIONAL_FEEDS.get_live_macro_dashboard) if prefer_live else None
        f_chain = pool.submit(INSTITUTIONAL_FEEDS.get_alpaca_options_chain, sym, spot, rate, True) if prefer_live else None
        f_vwap = pool.submit(INSTITUTIONAL_FEEDS.get_intraday_vwap_orb, sym) if prefer_live else None
        f_vh = pool.submit(compute_vpin_kyle_and_hawkes, sym, prefer_live)

        macro = f_macro.result() if f_macro else {}
        raw_chain = f_chain.result() if f_chain else []
        vwap_orb = f_vwap.result() if f_vwap else {
            "source": "OFFLINE_CALIBRATED",
            "vwap": round(spot * 0.9985, 2),
            "orb_15m_high": round(spot * 1.004, 2),
            "orb_15m_low": round(spot * 0.994, 2),
            "rvol": 1.15,
            "signal": "ABOVE VWAP (INTRADAY TREND)",
        }
        vh = f_vh.result()

    rate = float(macro.get("risk_free_rate", 0.0425))
    cpp = quant_math.AnalyticalPricingEngine()
    step = _strike_step(spot)
    hrs_rem = float(np.clip(hours_to_close, 0.5, 6.5))

    # ── 1. EXTRACT FRONT 0DTE/1DTE EXPIRY SURFACE OR CALIBRATED SKEW GRID ────
    chain_source = "CALIBRATED_0DTE_SURFACE"
    front_expiry = ""
    front_dte_days = max(0.35, hrs_rem / 6.5)

    strike_buckets: dict[float, dict] = {}
    chain_contracts = raw_chain.get("contracts", []) if isinstance(raw_chain, dict) else (raw_chain or [])
    if chain_contracts:
        valid = [
            c for c in chain_contracts
            if isinstance(c, dict) and float(c.get("mid", 0.0)) > 0 and 0.88 * spot <= float(c.get("strike", 0.0)) <= 1.12 * spot
        ]
        if valid:
            expiries = sorted({str(c.get("expiry", "")) for c in valid if c.get("expiry")})
            if expiries:
                front_expiry = expiries[0]
                front_contracts = [c for c in valid if str(c.get("expiry", "")) == front_expiry]
                if len(front_contracts) >= 6:
                    chain_source = "LIVE_ALPACA_0DTE_1DTE_SNAPSHOTS"
                    raw_dte = float(front_contracts[0].get("dte_days", 1.0))
                    front_dte_days = max(hrs_rem / 6.5, min(5.0, raw_dte if raw_dte > 0 else hrs_rem / 6.5))
                    for c in front_contracts:
                        k = round(float(c["strike"]), 2)
                        b = strike_buckets.setdefault(k, {"call": None, "put": None})
                        if str(c.get("option_type", "CALL")).upper() == "CALL":
                            b["call"] = c
                        else:
                            b["put"] = c

    T_front = max(0.15 / 365.0, front_dte_days / 365.0)

    if len(strike_buckets) < 7:
        # Build dense 15-strike 0DTE/1DTE grid around spot with realistic put skew
        strike_buckets = {}
        center_k = round(spot / step) * step
        base_iv = max(0.14, parkinson_rv * 1.08)
        for j in range(-7, 8):
            k = round(center_k + j * step, 2)
            if k <= 0:
                continue
            m_log = math.log(k / spot)
            skew_iv = max(0.10, base_iv * (1.0 - 1.35 * m_log + 3.2 * (m_log ** 2)))
            gc = cpp.black_scholes_greeks(spot, k, T_front, rate, skew_iv, True)
            gp = cpp.black_scholes_greeks(spot, k, T_front, rate, skew_iv, False)
            # Bell-shaped institutional OI concentration around round strikes
            dist_factor = math.exp(-0.5 * (j / 3.2) ** 2)
            round_boost = 1.45 if (int(round(k)) % 5 == 0) else 1.0
            c_oi = int(max(120, 4200 * dist_factor * round_boost * (1.25 if j >= 0 else 0.75)))
            p_oi = int(max(120, 4500 * dist_factor * round_boost * (1.30 if j <= 0 else 0.70)))
            strike_buckets[k] = {
                "call": {"strike": k, "mid": gc.price, "implied_vol": skew_iv, "open_interest": c_oi, "volume": int(c_oi * 0.45)},
                "put": {"strike": k, "mid": gp.price, "implied_vol": skew_iv * 1.02, "open_interest": p_oi, "volume": int(p_oi * 0.48)},
            }

    # ── 2. COMPUTE EXACT C++17 GEX, CHARM, VANNA, VOMMA & SPEED BY STRIKE ────
    sorted_strikes = sorted(strike_buckets.keys())
    atm_strike = min(sorted_strikes, key=lambda k: abs(k - spot))
    atm_b = strike_buckets[atm_strike]

    def _iv_of(leg_dict: dict | None, default_iv: float) -> float:
        if not leg_dict:
            return default_iv
        iv_raw = float(leg_dict.get("implied_vol") or 0.0)
        if iv_raw <= 0.01 and float(leg_dict.get("market_iv_pct") or 0.0) > 1.0:
            iv_raw = float(leg_dict["market_iv_pct"]) / 100.0
        return float(np.clip(iv_raw if iv_raw > 0.03 else default_iv, 0.08, 2.50))

    front_atm_iv = 0.5 * (
        _iv_of(atm_b.get("call"), parkinson_rv * 1.08) + _iv_of(atm_b.get("put"), parkinson_rv * 1.10)
    )
    gc_atm = cpp.black_scholes_greeks(spot, atm_strike, T_front, rate, front_atm_iv, True)
    gp_atm = cpp.black_scholes_greeks(spot, atm_strike, T_front, rate, front_atm_iv, False)

    atm_call_mid = float((atm_b.get("call") or {}).get("mid") or gc_atm.price)
    atm_put_mid = float((atm_b.get("put") or {}).get("mid") or gp_atm.price)
    atm_straddle_usd = round(max(0.25, atm_call_mid + atm_put_mid), 2)
    em_pct = round((atm_straddle_usd / spot) * 100.0, 2)
    upper_em = round(spot + atm_straddle_usd, 2)
    lower_em = round(spot - atm_straddle_usd, 2)

    strike_profile = []
    net_gex_m = 0.0
    net_charm_shares_hr = 0.0
    net_vanna_m = 0.0
    net_vomma_k = 0.0
    net_speed_m = 0.0

    max_call_gex = (-1e18, atm_strike)
    min_put_gex = (1e18, atm_strike)
    max_pin_density = (-1e18, atm_strike)

    for k in sorted_strikes:
        b = strike_buckets[k]
        c_leg = b.get("call")
        p_leg = b.get("put")
        c_iv = _iv_of(c_leg, front_atm_iv)
        p_iv = _iv_of(p_leg, front_atm_iv * 1.02)

        c_oi = max(25, int((c_leg or {}).get("open_interest") or (c_leg or {}).get("volume") or 250))
        p_oi = max(25, int((p_leg or {}).get("open_interest") or (p_leg or {}).get("volume") or 250))

        gc = cpp.black_scholes_greeks(spot, k, T_front, rate, c_iv, True)
        gp = cpp.black_scholes_greeks(spot, k, T_front, rate, p_iv, False)

        # Canonical Dealer Positioning: Dealers net +Call Gamma (overwriting supply) and -Put Gamma (hedging demand)
        call_gex_m = (c_oi * 100.0 * gc.gamma * (spot ** 2) * 0.01) / 1e6
        put_gex_m = -(p_oi * 100.0 * gp.gamma * (spot ** 2) * 0.01) / 1e6
        k_gex_m = call_gex_m + put_gex_m

        # Dealer delta = +c_oi*100*delta_c - p_oi*100*delta_p.
        # As t increases by 1 trading hour (dt = 1 / (252 * 6.5)), dealer delta shifts by d(DealerDelta)/dt * dt.
        # To stay delta-neutral, dealers must trade -d(DealerDelta)/dt * dt shares in the underlying!
        dt_hour = 1.0 / (252.0 * 6.5)
        dealer_charm_dt = (c_oi * 100.0 * gc.charm - p_oi * 100.0 * gp.charm) * dt_hour
        hedge_shares_per_hr = -dealer_charm_dt

        # Dealer Vanna hedge flow for a -1 vol-point (-0.01) IV crush:
        # d(DealerDelta) = (c_oi*100*vanna_c - p_oi*100*vanna_p) * (-0.01)
        # Underlying $ hedge flow = -d(DealerDelta) * spot
        d_sigma = -0.01
        dealer_d_delta_vanna = (c_oi * 100.0 * gc.vanna - p_oi * 100.0 * gp.vanna) * d_sigma
        vanna_flow_m = (-dealer_d_delta_vanna * spot) / 1e6

        vomma_k = ((c_oi * gc.vomma - p_oi * gp.vomma) * 100.0 * 0.0001) / 1e3
        speed_m = ((c_oi * gc.speed - p_oi * gp.speed) * 100.0 * (spot ** 3) * 0.0001) / 1e6

        net_gex_m += k_gex_m
        net_charm_shares_hr += hedge_shares_per_hr
        net_vanna_m += vanna_flow_m
        net_vomma_k += vomma_k
        net_speed_m += speed_m

        if call_gex_m > max_call_gex[0]:
            max_call_gex = (call_gex_m, k)
        if put_gex_m < min_put_gex[0]:
            min_put_gex = (put_gex_m, k)

        pin_weight = (abs(call_gex_m) + abs(put_gex_m)) * math.exp(-abs(k - spot) / max(1.0, atm_straddle_usd * 1.4))
        if pin_weight > max_pin_density[0]:
            max_pin_density = (pin_weight, k)

        strike_profile.append({
            "strike": k,
            "call_oi": c_oi,
            "put_oi": p_oi,
            "net_gex_m": round(k_gex_m, 4),
            "charm_hedge_shares_per_hr": round(hedge_shares_per_hr, 1),
            "vanna_flow_m_per_vol_drop": round(vanna_flow_m, 4),
            "vomma_k": round(vomma_k, 3),
            "speed_m": round(speed_m, 4),
        })

    # Zero-Gamma Flip interpolation across strikes
    zero_gamma_flip = atm_strike
    for idx in range(len(strike_profile) - 1):
        g0 = strike_profile[idx]["net_gex_m"]
        g1 = strike_profile[idx + 1]["net_gex_m"]
        if (g0 <= 0 <= g1) or (g0 >= 0 >= g1):
            k0 = strike_profile[idx]["strike"]
            k1 = strike_profile[idx + 1]["strike"]
            denom = abs(g1 - g0)
            zero_gamma_flip = round(k0 + (abs(g0) / denom) * (k1 - k0), 2) if denom > 1e-9 else k0
            break

    call_wall = max_call_gex[1]
    put_wall = min_put_gex[1]
    pin_magnet = max_pin_density[1]
    charm_shares_to_close = round(net_charm_shares_hr * hrs_rem, 0)

    # ── 3. INTRADAY REGIME FUSION & DEFINED-RISK 0DTE/1DTE CALLOUT ───────────
    vwap_px = float(vwap_orb.get("vwap") or spot)
    vwap_dist_pct = round(((spot / max(1e-6, vwap_px)) - 1.0) * 100.0, 3)
    orb_sig = str(vwap_orb.get("signal", "DAILY"))
    rvol = float(vwap_orb.get("rvol") or 1.0)
    iv_rv_ratio = round(front_atm_iv / max(0.08, parkinson_rv), 2)

    gex_regime = "POSITIVE_GAMMA_MEAN_REVERT_PIN" if net_gex_m >= 0 else "NEGATIVE_GAMMA_MOMENTUM_CASCADE"
    charm_flow_regime = (
        "DEALER_CHARM_BUYING_TAILWIND" if charm_shares_to_close > 2500
        else ("DEALER_CHARM_SELLING_PRESSURE" if charm_shares_to_close < -2500 else "NEUTRAL_CHARM_DRIFT")
    )

    # Intraday directional score (-100 .. +100)
    dir_score = 0.0
    if "BULLISH ORB" in orb_sig:
        dir_score += 24.0
    elif "BEARISH ORB" in orb_sig:
        dir_score -= 24.0
    dir_score += float(np.clip(vwap_dist_pct * 18.0, -18.0, 18.0))
    dir_score += float(np.clip((charm_shares_to_close / 25000.0) * 14.0, -16.0, 16.0))
    dir_score += float(np.clip(net_vanna_m * 4.5, -14.0, 14.0))
    dir_score += float(np.clip(((pin_magnet - spot) / max(0.5, atm_straddle_usd)) * (12.0 if net_gex_m >= 0 else -6.0), -12.0, 12.0))
    if net_gex_m < 0:
        dir_score *= 1.18  # Negative gamma amplifies breakout momentum
    dir_score = round(float(np.clip(dir_score, -100.0, 100.0)), 1)

    toxic_veto = (float(vh["vpin"]) >= 0.62) or (float(vh["hawkes"]["branching_ratio"]) >= 0.85)
    max_risk_usd = max(150.0, capital * (risk_pct / 100.0))
    width = step * 2.0

    def _snap(px: float) -> float:
        return round(max(step, round(px / step) * step), 2)

    if toxic_veto:
        recommended_structure = "NONE_SKIP"
        callout = "SKIP / NO TRADE (MICROSTRUCTURE VPIN/HAWKES TOXICITY VETO)"
        rationale = f"Order-flow toxicity elevated (VPIN={vh['vpin']}, Hawkes η={vh['hawkes']['branching_ratio']}). Stand aside on 0DTE gamma."
        net_type = "NONE"
        net_price = 0.0
        unit_max_loss = 0.0
        unit_max_profit = 0.0
        pop_pct = 50.0
        breakevens = []
        legs = []
    elif net_gex_m >= 0 and abs(dir_score) < 18.0 and iv_rv_ratio >= 0.98:
        # Positive Gamma Pin + Inside range -> 4-Leg 0DTE Iron Condor outside ±0.95x EM
        sc_k = _snap(max(spot + step, min(call_wall if call_wall > spot else upper_em, spot + atm_straddle_usd * 0.95)))
        lc_k = round(sc_k + width, 2)
        sp_k = _snap(min(spot - step, max(put_wall if put_wall < spot else lower_em, spot - atm_straddle_usd * 0.95)))
        lp_k = round(max(step, sp_k - width), 2)

        g_sc = cpp.black_scholes_greeks(spot, sc_k, T_front, rate, front_atm_iv * 0.99, True)
        g_lc = cpp.black_scholes_greeks(spot, lc_k, T_front, rate, front_atm_iv * 1.01, True)
        g_sp = cpp.black_scholes_greeks(spot, sp_k, T_front, rate, front_atm_iv * 1.03, False)
        g_lp = cpp.black_scholes_greeks(spot, lp_k, T_front, rate, front_atm_iv * 1.06, False)

        sc_px = max(0.05, round(g_sc.price * 0.99, 2))
        lc_px = max(0.02, round(g_lc.price * 1.01, 2))
        sp_px = max(0.05, round(g_sp.price * 0.99, 2))
        lp_px = max(0.02, round(g_lp.price * 1.01, 2))

        net_price = round(max(0.12, min(width * 0.72, (sc_px - lc_px) + (sp_px - lp_px))), 2)
        unit_max_loss = round(max(0.15, width - net_price), 2)
        unit_max_profit = net_price
        net_type = "CREDIT"
        pop_pct = round(float(np.clip((1.0 - abs(g_sc.delta) - abs(g_sp.delta)) * 100.0, 52.0, 86.0)), 1)
        breakevens = [round(sp_k - net_price, 2), round(sc_k + net_price, 2)]
        recommended_structure = "0DTE_IRON_CONDOR"
        callout = f"SELL 0DTE IRON CONDOR ({lp_k}/{sp_k}P — {sc_k}/{lc_k}C) @ ${net_price} CREDIT"
        rationale = (
            f"Positive Dealer GEX (+${net_gex_m:.2f}M) pins price toward ${pin_magnet} magnet; "
            f"Front IV/RV={iv_rv_ratio}x lets us harvest theta + charm decay (POP {pop_pct}%)."
        )
        legs = [
            {"side": "BUY", "option_type": "PUT", "strike": lp_k, "ratio": 1, "entry_price": lp_px},
            {"side": "SELL", "option_type": "PUT", "strike": sp_k, "ratio": 1, "entry_price": sp_px},
            {"side": "SELL", "option_type": "CALL", "strike": sc_k, "ratio": 1, "entry_price": sc_px},
            {"side": "BUY", "option_type": "CALL", "strike": lc_k, "ratio": 1, "entry_price": lc_px},
        ]
    elif dir_score >= 18.0:
        if net_gex_m < 0 or iv_rv_ratio < 1.05:
            # Momentum acceleration -> Bull Call Debit Spread
            lk = _snap(spot + step * 0.5)
            sk = round(lk + width, 2)
            g_l = cpp.black_scholes_greeks(spot, lk, T_front, rate, front_atm_iv, True)
            g_s = cpp.black_scholes_greeks(spot, sk, T_front, rate, front_atm_iv * 0.99, True)
            l_px = max(0.08, round(g_l.price * 1.01, 2))
            s_px = max(0.03, round(g_s.price * 0.99, 2))
            net_price = round(max(0.10, min(width * 0.78, l_px - s_px)), 2)
            unit_max_loss = net_price
            unit_max_profit = round(max(0.10, width - net_price), 2)
            net_type = "DEBIT"
            pop_pct = round(float(np.clip(50.0 + dir_score * 0.22, 51.0, 72.0)), 1)
            breakevens = [round(lk + net_price, 2)]
            recommended_structure = "0DTE_BULL_CALL_DEBIT_SPREAD"
            callout = f"BUY 0DTE CALL DEBIT SPREAD (${lk}/${sk}C) @ ${net_price} DEBIT"
            rationale = (
                f"Bullish Intraday Score ({dir_score:+.1f}) + {charm_flow_regime.replace('_',' ')} "
                f"({charm_shares_to_close:+,.0f} shs into close) + {gex_regime.replace('_',' ')}."
            )
            legs = [
                {"side": "BUY", "option_type": "CALL", "strike": lk, "ratio": 1, "entry_price": l_px},
                {"side": "SELL", "option_type": "CALL", "strike": sk, "ratio": 1, "entry_price": s_px},
            ]
        else:
            # Rich IV + Bullish drift -> Bull Put Credit Spread anchored at Put Support
            sk = _snap(min(spot - step, spot - atm_straddle_usd * 0.65))
            lk = round(max(step, sk - width), 2)
            g_s = cpp.black_scholes_greeks(spot, sk, T_front, rate, front_atm_iv * 1.03, False)
            g_l = cpp.black_scholes_greeks(spot, lk, T_front, rate, front_atm_iv * 1.06, False)
            s_px = max(0.08, round(g_s.price * 0.99, 2))
            l_px = max(0.02, round(g_l.price * 1.01, 2))
            net_price = round(max(0.10, min(width * 0.65, s_px - l_px)), 2)
            unit_max_loss = round(max(0.15, width - net_price), 2)
            unit_max_profit = net_price
            net_type = "CREDIT"
            pop_pct = round(float(np.clip((1.0 - abs(g_s.delta)) * 100.0, 56.0, 84.0)), 1)
            breakevens = [round(sk - net_price, 2)]
            recommended_structure = "0DTE_BULL_PUT_CREDIT_SPREAD"
            callout = f"SELL 0DTE PUT CREDIT SPREAD (${lk}/${sk}P) @ ${net_price} CREDIT"
            rationale = (
                f"Bullish Intraday Tape ({dir_score:+.1f}) with rich Front IV/RV ({iv_rv_ratio}x) "
                f"and Put Wall floor at ${put_wall} (POP {pop_pct}%)."
            )
            legs = [
                {"side": "BUY", "option_type": "PUT", "strike": lk, "ratio": 1, "entry_price": l_px},
                {"side": "SELL", "option_type": "PUT", "strike": sk, "ratio": 1, "entry_price": s_px},
            ]
    elif dir_score <= -18.0:
        if net_gex_m < 0 or iv_rv_ratio < 1.05:
            lk = _snap(spot - step * 0.5)
            sk = round(max(step, lk - width), 2)
            g_l = cpp.black_scholes_greeks(spot, lk, T_front, rate, front_atm_iv * 1.02, False)
            g_s = cpp.black_scholes_greeks(spot, sk, T_front, rate, front_atm_iv * 1.04, False)
            l_px = max(0.08, round(g_l.price * 1.01, 2))
            s_px = max(0.03, round(g_s.price * 0.99, 2))
            net_price = round(max(0.10, min(width * 0.78, l_px - s_px)), 2)
            unit_max_loss = net_price
            unit_max_profit = round(max(0.10, width - net_price), 2)
            net_type = "DEBIT"
            pop_pct = round(float(np.clip(50.0 + abs(dir_score) * 0.22, 51.0, 72.0)), 1)
            breakevens = [round(lk - net_price, 2)]
            recommended_structure = "0DTE_BEAR_PUT_DEBIT_SPREAD"
            callout = f"BUY 0DTE PUT DEBIT SPREAD (${lk}/${sk}P) @ ${net_price} DEBIT"
            rationale = (
                f"Bearish Intraday Score ({dir_score:+.1f}) + {charm_flow_regime.replace('_',' ')} "
                f"({charm_shares_to_close:+,.0f} shs into close) + Negative Gamma cascade risk."
            )
            legs = [
                {"side": "BUY", "option_type": "PUT", "strike": lk, "ratio": 1, "entry_price": l_px},
                {"side": "SELL", "option_type": "PUT", "strike": sk, "ratio": 1, "entry_price": s_px},
            ]
        else:
            sk = _snap(max(spot + step, spot + atm_straddle_usd * 0.65))
            lk = round(sk + width, 2)
            g_s = cpp.black_scholes_greeks(spot, sk, T_front, rate, front_atm_iv, True)
            g_l = cpp.black_scholes_greeks(spot, lk, T_front, rate, front_atm_iv * 1.02, True)
            s_px = max(0.08, round(g_s.price * 0.99, 2))
            l_px = max(0.02, round(g_l.price * 1.01, 2))
            net_price = round(max(0.10, min(width * 0.65, s_px - l_px)), 2)
            unit_max_loss = round(max(0.15, width - net_price), 2)
            unit_max_profit = net_price
            net_type = "CREDIT"
            pop_pct = round(float(np.clip((1.0 - abs(g_s.delta)) * 100.0, 56.0, 84.0)), 1)
            breakevens = [round(sk + net_price, 2)]
            recommended_structure = "0DTE_BEAR_CALL_CREDIT_SPREAD"
            callout = f"SELL 0DTE CALL CREDIT SPREAD (${sk}/${lk}C) @ ${net_price} CREDIT"
            rationale = (
                f"Bearish Intraday Tape ({dir_score:+.1f}) capped below Call Wall ${call_wall} "
                f"with rich Front IV/RV ({iv_rv_ratio}x, POP {pop_pct}%)."
            )
            legs = [
                {"side": "SELL", "option_type": "CALL", "strike": sk, "ratio": 1, "entry_price": s_px},
                {"side": "BUY", "option_type": "CALL", "strike": lk, "ratio": 1, "entry_price": l_px},
            ]
    else:
        recommended_structure = "NONE_SKIP"
        callout = "SKIP / NO TRADE (CHOPPY LOW-CONVICTION INTRADAY TAPE)"
        rationale = (
            f"Directional score ({dir_score:+.1f}) below threshold and Negative Gamma / cheap IV ({iv_rv_ratio}x) "
            f"disfavors short-vol pinning. Preserve intraday risk budget."
        )
        net_type = "NONE"
        net_price = 0.0
        unit_max_loss = 0.0
        unit_max_profit = 0.0
        pop_pct = 50.0
        breakevens = []
        legs = []

    contracts = max(1, int(max_risk_usd / (unit_max_loss * 100.0))) if unit_max_loss > 0 else 0

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "engine_version": "v20.0_CPP17_CHARM_VANNA_0DTE",
        "symbol": sym,
        "spot": round(spot, 2),
        "surface_source": chain_source,
        "front_expiry": front_expiry or "FRONT_0DTE_1DTE",
        "effective_dte_days": round(front_dte_days, 2),
        "hours_to_close": hrs_rem,
        "expected_move_cone": {
            "atm_strike": atm_strike,
            "front_atm_iv_pct": round(front_atm_iv * 100.0, 1),
            "parkinson_rv_20d_pct": round(parkinson_rv * 100.0, 1),
            "iv_to_rv_ratio": iv_rv_ratio,
            "atm_straddle_usd": atm_straddle_usd,
            "expected_move_pct": em_pct,
            "upper_band_price": upper_em,
            "lower_band_price": lower_em,
        },
        "cpp17_atm_higher_order_greeks": {
            "call_delta": round(float(gc_atm.delta), 4),
            "gamma": round(float(gc_atm.gamma), 5),
            "theta_per_day": round(float(gc_atm.theta) / 365.0, 4),
            "vanna": round(float(gc_atm.vanna), 5),
            "vomma": round(float(gc_atm.vomma), 5),
            "charm_annualized": round(float(gc_atm.charm), 4),
            "charm_delta_per_hour": round(float(gc_atm.charm) / (252.0 * 6.5), 5),
            "speed": round(float(gc_atm.speed), 6),
            "color": round(float(gc_atm.color), 5),
        },
        "dealer_positioning": {
            "gex_regime": gex_regime,
            "charm_flow_regime": charm_flow_regime,
            "net_gex_m": round(net_gex_m, 3),
            "net_charm_shares_per_hr": round(net_charm_shares_hr, 0),
            "projected_charm_shares_to_close": charm_shares_to_close,
            "net_vanna_flow_m_per_1pt_iv_drop": round(net_vanna_m, 3),
            "net_vomma_k": round(net_vomma_k, 2),
            "net_speed_m": round(net_speed_m, 4),
            "call_wall_strike": call_wall,
            "put_wall_strike": put_wall,
            "zero_gamma_flip_strike": zero_gamma_flip,
            "max_charm_pin_magnet_strike": pin_magnet,
        },
        "intraday_microstructure": {
            "vwap": round(vwap_px, 2),
            "vwap_distance_pct": vwap_dist_pct,
            "orb_15m_high": vwap_orb.get("orb_15m_high"),
            "orb_15m_low": vwap_orb.get("orb_15m_low"),
            "rvol": round(rvol, 2),
            "vwap_orb_signal": orb_sig,
            "vpin_toxicity": vh["vpin"],
            "hawkes_branching_ratio": vh["hawkes"]["branching_ratio"],
            "intraday_directional_score": dir_score,
        },
        "trade_ticket": {
            "recommended_structure": recommended_structure,
            "play_callout": callout,
            "rationale": rationale,
            "net_type": net_type,
            "net_limit_price": net_price,
            "contracts": contracts,
            "max_profit_usd": round(unit_max_profit * 100.0 * contracts, 2),
            "max_loss_usd": round(unit_max_loss * 100.0 * contracts, 2),
            "probability_of_profit_pct": pop_pct,
            "breakeven_prices": breakevens,
            "expiry_date": front_expiry,
            "legs": legs,
        },
        "strike_profile": strike_profile,
    }
