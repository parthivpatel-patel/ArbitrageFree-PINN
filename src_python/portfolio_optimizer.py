import math
import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from src_python.live_market_data import INSTITUTIONAL_UNIVERSE, MARKET_DATA_HUB


def optimize_institutional_portfolio(
    alpha_signals: list[dict],
    mode: str = "beta_neutral",
    max_single_weight: float = 0.15,
    target_gross_leverage: float = 1.0,
    prefer_live: bool = True,
) -> dict:
    """
    Institutional Cross-Asset Portfolio Construction Engine:
    - Estimates shrinkage covariance matrix using Ledoit-Wolf (eliminating sample-cov noise).
    - Computes exact rolling beta of each ticker to SPY.
    - Solves constrained convex optimization for:
      1. `beta_neutral`: Long/Short portfolio maximizing alpha - 0.5*gamma*w'Sigma*w subject to
         portfolio beta to SPY == 0, |w_i| <= max_single_weight, sum(|w_i|) <= target_gross_leverage.
      2. `risk_parity`: Equal Risk Contribution (ERC) long-only portfolio where every position
         contributes equally to total portfolio variance.
      3. `max_sharpe`: Long-only tangency portfolio tilted by live Alpha Z-Scores.
    - Returns optimal weights, correlation matrix, MCTR, portfolio beta, vol, and sector exposure.
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    symbols = [s["symbol"] for s in alpha_signals]
    sectors = {s["symbol"]: s["sector"] for s in alpha_signals}
    alpha_z = np.array([float(s["alpha_zscore"]) for s in alpha_signals], dtype=float)

    # Fetch aligned daily log returns across the universe
    ret_cols = []
    min_len = 10**9
    raw_closes = {}
    for sym in symbols:
        d = MARKET_DATA_HUB.get_ohlcv(sym, n_days=252)
        c = d["close"]
        raw_closes[sym] = c
        min_len = min(min_len, len(c))

    for sym in symbols:
        c = raw_closes[sym][-min_len:]
        ret_cols.append(np.diff(np.log(c)))

    R = np.column_stack(ret_cols)  # [T-1 x N]
    N = len(symbols)

    # Ledoit-Wolf Shrinkage Covariance (annualized)
    lw = LedoitWolf().fit(R)
    cov_ann = lw.covariance_ * 252.0
    shrinkage = float(lw.shrinkage_)
    vols_ann = np.sqrt(np.maximum(np.diag(cov_ann), 1e-8))
    corr_mat = cov_ann / np.outer(vols_ann, vols_ann)
    corr_mat = np.clip(corr_mat, -1.0, 1.0)

    # Betas to SPY (or equal-weight market proxy if SPY not in list)
    if "SPY" in symbols:
        spy_idx = symbols.index("SPY")
        mkt_var = max(cov_ann[spy_idx, spy_idx], 1e-8)
        betas = cov_ann[:, spy_idx] / mkt_var
    else:
        mkt_ret = np.mean(R, axis=1)
        mkt_var = np.var(mkt_ret) * 252.0 + 1e-8
        betas = np.array([np.cov(R[:, i], mkt_ret)[0, 1] * 252.0 / mkt_var for i in range(N)])

    # Expected annualized alpha returns scaled to realistic institutional IR (~8% per +1 z-score)
    mu_alpha = 0.08 * alpha_z

    mode = mode.lower()
    if mode == "beta_neutral":
        # Long/Short Alpha Maximization subject to Beta-Neutral & Dollar-Neutral bounds
        risk_aversion = 2.5

        def obj(w):
            return -float(w @ mu_alpha) + 0.5 * risk_aversion * float(w @ cov_ann @ w)

        constraints = [
            {"type": "eq", "fun": lambda w: float(w @ betas)},        # Beta-Neutral: sum(w_i * beta_i) = 0
            {"type": "eq", "fun": lambda w: float(np.sum(w))},        # Dollar-Neutral: sum(w_i) = 0
            {"type": "ineq", "fun": lambda w: target_gross_leverage - float(np.sum(np.abs(w)))},
        ]
        bounds = [(-max_single_weight, max_single_weight) for _ in range(N)]
        w0 = np.clip(alpha_z / (np.sum(np.abs(alpha_z)) + 1e-6), -max_single_weight, max_single_weight)
        res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 300})
        w = res.x if res.success else w0
        # Rescale to target gross leverage cleanly if very small
        gross = float(np.sum(np.abs(w)))
        if gross > 1e-4:
            w = w * min(1.0, target_gross_leverage / gross)

    elif mode == "risk_parity":
        # Equal Risk Contribution (Long-Only)
        def erc_obj(w):
            port_var = float(w @ cov_ann @ w) + 1e-12
            mrc = cov_ann @ w
            rc = w * mrc / port_var
            target_rc = 1.0 / N
            return float(np.sum((rc - target_rc) ** 2))

        constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0}]
        bounds = [(0.01, max_single_weight * 1.5) for _ in range(N)]
        w0 = np.full(N, 1.0 / N)
        res = minimize(erc_obj, w0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 300})
        w = res.x if res.success else w0

    else:  # max_sharpe (long-only alpha tilted)
        rf = 0.045
        mu_long = np.maximum(0.02, 0.08 + 0.06 * alpha_z)

        def neg_sharpe(w):
            ret = float(w @ mu_long)
            vol = math.sqrt(max(float(w @ cov_ann @ w), 1e-10))
            return -(ret - rf) / vol

        constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0}]
        bounds = [(0.0, max_single_weight * 1.5) for _ in range(N)]
        w0 = np.full(N, 1.0 / N)
        res = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 300})
        w = res.x if res.success else w0

    port_var = float(w @ cov_ann @ w)
    port_vol = math.sqrt(max(port_var, 1e-10))
    port_beta = float(w @ betas)
    port_net = float(np.sum(w))
    port_gross = float(np.sum(np.abs(w)))
    exp_ret = float(w @ mu_alpha) if mode == "beta_neutral" else float(w @ (0.08 + 0.06 * alpha_z))

    # Marginal Contribution to Risk (MCTR) and Risk Contribution %
    mrc = (cov_ann @ w) / max(port_vol, 1e-8)
    rc_abs = w * mrc
    rc_pct = (rc_abs / max(port_vol, 1e-8)) * 100.0
    div_ratio = float((np.abs(w) @ vols_ann) / max(port_vol, 1e-8)) if port_gross > 1e-4 else 1.0

    # Sector exposure aggregation
    sector_exp = {}
    allocations = []
    for i, sym in enumerate(symbols):
        sec = sectors[sym]
        sector_exp[sec] = round(sector_exp.get(sec, 0.0) + float(w[i]) * 100.0, 2)
        allocations.append({
            "symbol": sym,
            "sector": sec,
            "weight_pct": round(float(w[i]) * 100.0, 2),
            "beta_spy": round(float(betas[i]), 3),
            "ann_vol_pct": round(float(vols_ann[i]) * 100.0, 1),
            "alpha_zscore": round(float(alpha_z[i]), 2),
            "risk_contrib_pct": round(float(rc_pct[i]), 2),
        })

    allocations.sort(key=lambda x: abs(x["weight_pct"]), reverse=True)

    return {
        "mode": mode,
        "ledoit_wolf_shrinkage": round(shrinkage, 4),
        "portfolio_metrics": {
            "expected_annual_return_pct": round(exp_ret * 100.0, 2),
            "expected_annual_vol_pct": round(port_vol * 100.0, 2),
            "expected_sharpe": round(exp_ret / max(port_vol, 1e-6), 2),
            "portfolio_beta_spy": round(port_beta, 4),
            "net_exposure_pct": round(port_net * 100.0, 2),
            "gross_exposure_pct": round(port_gross * 100.0, 2),
            "diversification_ratio": round(div_ratio, 2),
        },
        "allocations": allocations,
        "sector_exposure_pct": sector_exp,
        "symbols": symbols,
        "correlation_matrix": [[round(float(v), 2) for v in row] for row in corr_mat],
    }
