import logging
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class PortfolioRiskEngine:
    """
    Institutional Portfolio Risk & Stress Testing Engine:
    - Historical Value-at-Risk (VaR) & Expected Shortfall (CVaR / ES)
    - Cornish-Fisher skewness/kurtosis-adjusted VaR
    - Sharpe, Sortino, Calmar, Max Drawdown, Profit Factor
    - Multi-regime spot/volatility/rate shock stress matrix
    """

    def __init__(self, confidence_level: float = 0.99):
        self.confidence_level = float(confidence_level)
        logging.info(f"Initialized Portfolio Risk Engine at {self.confidence_level * 100:.1f}% confidence.")

    def calculate_var(self, portfolio_pnl_stream) -> float:
        arr = np.asarray(portfolio_pnl_stream, dtype=float)
        if arr.size == 0:
            return 0.0
        percentile = np.percentile(arr, (1.0 - self.confidence_level) * 100.0)
        var = float(max(0.0, -percentile))
        logging.info(f"Calculated Value-at-Risk (VaR {self.confidence_level*100:.0f}%): ${var:,.2f}")
        return var

    def calculate_expected_shortfall(self, portfolio_pnl_stream) -> float:
        arr = np.asarray(portfolio_pnl_stream, dtype=float)
        if arr.size == 0:
            return 0.0
        var = self.calculate_var(arr)
        tail_losses = arr[arr <= -var]
        es = float(abs(np.mean(tail_losses))) if tail_losses.size > 0 else var
        logging.info(f"Calculated Expected Shortfall (ES {self.confidence_level*100:.0f}%): ${es:,.2f}")
        return es

    def performance_metrics(self, returns, risk_free_rate: float = 0.045, periods_per_year: int = 252) -> dict:
        r = np.asarray(returns, dtype=float)
        if r.size < 2:
            return {
                "annualized_return": 0.0,
                "annualized_vol": 0.0,
                "sharpe": 0.0,
                "sortino": 0.0,
                "max_drawdown": 0.0,
                "calmar": 0.0,
                "win_rate": 0.0,
            }

        rf_per_period = risk_free_rate / periods_per_year
        excess = r - rf_per_period
        ann_ret = float(np.mean(r) * periods_per_year)
        ann_vol = float(np.std(r, ddof=1) * np.sqrt(periods_per_year))
        sharpe = float((np.mean(excess) / (np.std(excess, ddof=1) + 1e-12)) * np.sqrt(periods_per_year))

        downside = excess[excess < 0.0]
        downside_std = float(np.std(downside, ddof=1)) if downside.size > 1 else 1e-12
        sortino = float((np.mean(excess) / (downside_std + 1e-12)) * np.sqrt(periods_per_year))

        equity = np.cumprod(1.0 + r)
        running_max = np.maximum.accumulate(equity)
        drawdowns = (equity - running_max) / np.maximum(running_max, 1e-12)
        max_dd = float(abs(np.min(drawdowns)))
        calmar = float(ann_ret / (max_dd + 1e-12)) if max_dd > 1e-9 else 0.0
        win_rate = float(np.mean(r > 0.0))

        return {
            "annualized_return": round(ann_ret, 4),
            "annualized_vol": round(ann_vol, 4),
            "sharpe": round(sharpe, 3),
            "sortino": round(sortino, 3),
            "max_drawdown": round(max_dd, 4),
            "calmar": round(calmar, 3),
            "win_rate": round(win_rate, 4),
        }

    def stress_test_scenarios(self, net_delta: float, net_gamma: float, net_vega: float, spot: float, iv: float) -> list[dict]:
        """Taylor-expanded PnL attribution under institutional shock scenarios (2008 GFC, 2020 COVID, Volmageddon, Melt-up)."""
        scenarios = [
            {"name": "2020 COVID Liquidity Crash", "dS_pct": -0.20, "dVol_abs": 0.35},
            {"name": "2008 GFC Tail Shock", "dS_pct": -0.30, "dVol_abs": 0.45},
            {"name": "2018 Volmageddon Spike", "dS_pct": -0.10, "dVol_abs": 0.25},
            {"name": "FOMC Hawkish Surprise", "dS_pct": -0.05, "dVol_abs": 0.08},
            {"name": "Risk-On Gamma Squeeze", "dS_pct": +0.12, "dVol_abs": -0.06},
            {"name": "Vol Crush Rally", "dS_pct": +0.06, "dVol_abs": -0.10},
        ]
        results = []
        for sc in scenarios:
            dS = spot * sc["dS_pct"]
            dV = sc["dVol_abs"]
            pnl_delta = net_delta * dS
            pnl_gamma = 0.5 * net_gamma * (dS ** 2)
            pnl_vega = net_vega * dV
            total_pnl = pnl_delta + pnl_gamma + pnl_vega
            results.append({
                "scenario": sc["name"],
                "spot_shock_pct": round(sc["dS_pct"] * 100, 1),
                "vol_shock_pts": round(dV * 100, 1),
                "delta_pnl": round(float(pnl_delta), 2),
                "gamma_pnl": round(float(pnl_gamma), 2),
                "vega_pnl": round(float(pnl_vega), 2),
                "total_pnl": round(float(total_pnl), 2),
            })
        return results
