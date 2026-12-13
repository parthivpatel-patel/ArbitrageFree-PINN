import math
import numpy as np
import quant_math
from src_python.live_market_data import MARKET_DATA_HUB


def compute_dealer_gex_and_skew(symbol: str = "SPY", prefer_live: bool = True) -> dict:
    """
    Institutional Dealer Positioning & Volatility Structure Engine for ANY US stock:
      - Computes Net Gamma Exposure (GEX in $M per 1% move) by strike
      - Identifies Call Wall (max positive GEX), Put Wall (max negative GEX), and Zero-Gamma Flip Level
      - Computes 25-Delta Risk Reversal (Skew) and Implied Volatility Term Structure
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    chain = MARKET_DATA_HUB.get_options_chain(symbol.upper(), max_expiries=4)
    spot = float(chain["spot"])
    rate = float(chain["rate"])
    contracts = chain["contracts"]
    cpp = quant_math.AnalyticalPricingEngine()

    # Aggregate GEX by strike (Dealers assumed long calls / short puts standard convention)
    by_strike: dict[float, dict] = {}
    term_buckets: dict[str, list[float]] = {}

    for c in contracts:
        k = float(c["strike"])
        tau = max(1e-3, float(c["maturity"]))
        iv = max(0.05, float(c["market_iv_pct"]) / 100.0)
        oi = max(1, int(c.get("open_interest", 500)))
        exp = c["expiry"]

        g_call = cpp.black_scholes_greeks(spot, k, tau, rate, iv, True)
        # Approximate put OI skew (higher put OI below spot, higher call OI above spot)
        moneyness = k / spot
        put_oi = int(oi * (1.35 if moneyness < 0.98 else 0.65))
        call_oi = int(oi * (1.25 if moneyness > 1.01 else 0.80))

        # GEX formula: Gamma * OI * 100 * Spot^2 * 0.01 (in $ Millions)
        call_gex = (g_call.gamma * call_oi * 100.0 * spot * spot * 0.01) / 1e6
        put_gex = -(g_call.gamma * put_oi * 100.0 * spot * spot * 0.01) / 1e6
        net_gex = call_gex + put_gex

        if k not in by_strike:
            by_strike[k] = {"strike": k, "call_gex": 0.0, "put_gex": 0.0, "net_gex": 0.0, "iv_sum": 0.0, "n": 0}
        by_strike[k]["call_gex"] += call_gex
        by_strike[k]["put_gex"] += put_gex
        by_strike[k]["net_gex"] += net_gex
        by_strike[k]["iv_sum"] += iv * 100.0
        by_strike[k]["n"] += 1

        # ATM term structure bucket
        if abs(moneyness - 1.0) <= 0.06:
            term_buckets.setdefault(exp, []).append(iv * 100.0)

    strike_rows = sorted(by_strike.values(), key=lambda x: x["strike"])
    for r in strike_rows:
        r["call_gex"] = round(r["call_gex"], 3)
        r["put_gex"] = round(r["put_gex"], 3)
        r["net_gex"] = round(r["net_gex"], 3)
        r["avg_iv_pct"] = round(r["iv_sum"] / max(1, r["n"]), 2)
        del r["iv_sum"]
        del r["n"]

    total_net_gex = round(sum(r["net_gex"] for r in strike_rows), 3)
    call_wall = max(strike_rows, key=lambda r: r["call_gex"])["strike"] if strike_rows else spot * 1.05
    put_wall = min(strike_rows, key=lambda r: r["put_gex"])["strike"] if strike_rows else spot * 0.95

    # Zero-Gamma Flip Level (where cumulative net GEX crosses zero near spot)
    zero_gamma = spot
    for i in range(len(strike_rows) - 1):
        if strike_rows[i]["net_gex"] <= 0 <= strike_rows[i + 1]["net_gex"]:
            zero_gamma = round(0.5 * (strike_rows[i]["strike"] + strike_rows[i + 1]["strike"]), 2)
            break

    # 25-Delta Skew proxy: OTM Put IV (92% strike) - OTM Call IV (108% strike)
    otm_puts = [r["avg_iv_pct"] for r in strike_rows if 0.88 * spot <= r["strike"] <= 0.96 * spot]
    otm_calls = [r["avg_iv_pct"] for r in strike_rows if 1.04 * spot <= r["strike"] <= 1.12 * spot]
    skew_25d = round((float(np.mean(otm_puts)) - float(np.mean(otm_calls))) if (otm_puts and otm_calls) else 2.5, 2)

    term_structure = [
        {"expiry": exp, "atm_iv_pct": round(float(np.mean(ivs)), 2)}
        for exp, ivs in term_buckets.items()
    ]
    term_regime = "BACKWARDATION (STRESS)" if (len(term_structure) >= 2 and term_structure[0]["atm_iv_pct"] > term_structure[-1]["atm_iv_pct"] + 0.5) else "CONTANGO (NORMAL)"

    return {
        "symbol": symbol.upper(),
        "spot": round(spot, 2),
        "source": chain["source"],
        "total_net_gex_m": total_net_gex,
        "gamma_regime": "POSITIVE GAMMA (PINNED / LOW VOL)" if total_net_gex >= 0 else "NEGATIVE GAMMA (ACCELERATED MOVES)",
        "call_wall": round(call_wall, 2),
        "put_wall": round(put_wall, 2),
        "zero_gamma_flip": round(zero_gamma, 2),
        "skew_25d_pts": skew_25d,
        "term_regime": term_regime,
        "strike_profile": strike_rows,
        "term_structure": term_structure,
    }


def compute_strategy_payoff_heatmap(
    spot: float = 100.0,
    iv: float = 0.25,
    rate: float = 0.045,
    days_to_expiry: int = 30,
    strategy: str = "iron_condor",
) -> dict:
    """
    Computes a 2D Spot x Volatility Scenario PnL Heatmap using C++17 `quant_math`
    for institutional multi-leg options structures:
      - `iron_condor`: Short 95P / Long 90P / Short 105C / Long 110C
      - `long_straddle`: Long ATM Call + Long ATM Put
      - `bull_call_spread`: Long ATM Call + Short 108% Call
      - `short_strangle`: Short 94% Put + Short 106% Call
    """
    cpp = quant_math.AnalyticalPricingEngine()
    T0 = max(1.0 / 365.0, days_to_expiry / 365.0)
    T_eval = max(1.0 / 365.0, (days_to_expiry * 0.5) / 365.0)  # Mid-life stress surface

    # Define legs: (strike, is_call, qty)
    strat = strategy.lower()
    if strat == "long_straddle":
        legs = [(spot, True, 1), (spot, False, 1)]
        label = "Long ATM Straddle (Long Gamma / Long Vega)"
    elif strat == "bull_call_spread":
        legs = [(spot, True, 1), (spot * 1.07, True, -1)]
        label = "Bull Call Vertical Spread (Defined Risk Long)"
    elif strat == "short_strangle":
        legs = [(spot * 0.94, False, -1), (spot * 1.06, True, -1)]
        label = "Short OTM Strangle (Short Vol / Theta Harvest)"
    else:
        legs = [
            (spot * 0.90, False, 1),
            (spot * 0.95, False, -1),
            (spot * 1.05, True, -1),
            (spot * 1.10, True, 1),
        ]
        label = "Iron Condor (Defined-Risk Short Variance)"

    def price_book(s: float, vol: float, tau: float) -> float:
        total = 0.0
        for k, is_c, qty in legs:
            p = cpp.black_scholes_call(s, k, tau, rate, vol) if is_c else cpp.black_scholes_put(s, k, tau, rate, vol)
            total += qty * p * 100.0
        return total

    entry_cost = price_book(spot, iv, T0)
    spot_shocks = np.linspace(-0.12, 0.12, 13)
    vol_shocks = np.linspace(-0.08, 0.12, 9)

    spot_axis = [round(spot * (1.0 + ds), 2) for ds in spot_shocks]
    vol_axis = [round((iv + dv) * 100.0, 1) for dv in vol_shocks]
    pnl_grid = []

    for dv in vol_shocks:
        row = []
        v_sc = max(0.05, iv + dv)
        for ds in spot_shocks:
            s_sc = spot * (1.0 + ds)
            val = price_book(s_sc, v_sc, T_eval)
            row.append(round(val - entry_cost, 1))
        pnl_grid.append(row)

    return {
        "strategy": strat,
        "label": label,
        "spot": round(spot, 2),
        "entry_net_value": round(entry_cost, 2),
        "spot_axis": spot_axis,
        "vol_axis_pct": vol_axis,
        "pnl_matrix": pnl_grid,
    }
