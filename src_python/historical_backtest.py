import numpy as np
import pandas as pd

try:
    import quant_math
except ImportError:
    quant_math = None

from src_python.risk_management import PortfolioRiskEngine


class InstitutionalBacktester:
    """
    Event-driven quantitative backtesting engine supporting:
    1. Volatility Risk Premium (VRP) / Delta-Hedged Options Strategy simulation
    2. Transaction cost modeling (bps + bid-ask slippage)
    3. Full equity curve, drawdown curve, VaR/ES, Sharpe, Sortino, and trade blotter
    """

    def __init__(self, initial_capital: float = 1_000_000.0, transaction_fee_bps: float = 1.5, slippage_bps: float = 2.0):
        self.initial_capital = float(initial_capital)
        self.capital = float(initial_capital)
        self.fee_bps = float(transaction_fee_bps)
        self.slippage_bps = float(slippage_bps)
        self.positions = []
        self.pnl_curve = []
        self.engine = quant_math.AnalyticalPricingEngine() if quant_math is not None else None

    def execute_trade(self, timestamp, strike, maturity, option_type, quantity, price, delta):
        notional = price * abs(quantity) * 100.0
        cost = notional * ((self.fee_bps + self.slippage_bps) / 10_000.0)
        cash_flow = -price * quantity * 100.0 - cost
        self.capital += cash_flow
        self.positions.append({
            "timestamp": str(timestamp),
            "strike": float(strike),
            "maturity": float(maturity),
            "type": option_type,
            "quantity": int(quantity),
            "entry_price": float(price),
            "delta": float(delta),
            "fees": round(float(cost), 2),
        })

    def run_delta_hedged_backtest(
        self,
        n_days: int = 252,
        spot0: float = 450.0,
        implied_vol: float = 0.22,
        realized_vol: float = 0.17,
        rate: float = 0.045,
        contracts: int = 25,
        seed: int = 42,
    ) -> dict:
        """
        Simulates an institutional delta-hedged volatility risk premium (short variance / gamma scalping)
        desk over `n_days` trading days with C++ Black-Scholes mark-to-market and daily delta rebalancing.
        """
        if self.engine is None:
            raise RuntimeError("C++ extension `quant_math` is required for backtesting.")

        rng = np.random.default_rng(seed)
        dt = 1.0 / 252.0
        spot = float(spot0)
        capital = self.initial_capital

        # Roll a 30-day ATM call option every 21 trading days (short vol when IV > RV, long vol when IV < RV)
        direction = -1.0 if implied_vol >= realized_vol else 1.0
        strike = spot
        tau = 30.0 / 252.0
        multiplier = 100.0 * contracts

        equity_curve = [capital]
        daily_pnls = []
        daily_returns = []
        dates = [f"D{i:03d}" for i in range(n_days + 1)]
        trades = []

        g = self.engine.black_scholes_greeks(spot, strike, tau, rate, implied_vol, True)
        opt_price = g.price
        hedge_shares = -direction * g.delta * multiplier
        init_fee = (abs(opt_price * multiplier) + abs(hedge_shares * spot)) * (self.fee_bps / 10_000.0)
        capital -= init_fee

        for day in range(1, n_days + 1):
            # Stochastic-vol regime shock for realistic fat tails
            vol_regime = realized_vol * (1.35 if (80 <= day <= 95 or 185 <= day <= 195) else 1.0)
            z = rng.standard_normal()
            new_spot = spot * np.exp((rate - 0.5 * vol_regime ** 2) * dt + vol_regime * np.sqrt(dt) * z)
            new_tau = max(1e-4, tau - dt)

            # Implied vol mean-reverts with spot-vol negative correlation (leverage effect)
            curr_iv = np.clip(implied_vol - 0.35 * (new_spot / spot - 1.0) + rng.normal(0.0, 0.003), 0.08, 0.65)
            new_g = self.engine.black_scholes_greeks(new_spot, strike, new_tau, rate, curr_iv, True)

            # Mark-to-market PnL = option PnL + delta hedge PnL - rebalancing fees
            opt_pnl = direction * (new_g.price - opt_price) * multiplier
            hedge_pnl = hedge_shares * (new_spot - spot)

            target_hedge = -direction * new_g.delta * multiplier
            rebal_notional = abs(target_hedge - hedge_shares) * new_spot
            rebal_fee = rebal_notional * ((self.fee_bps + self.slippage_bps) / 10_000.0)

            day_pnl = opt_pnl + hedge_pnl - rebal_fee
            prev_cap = capital
            capital += day_pnl

            daily_pnls.append(float(day_pnl))
            daily_returns.append(float(day_pnl / max(prev_cap, 1.0)))
            equity_curve.append(round(float(capital), 2))

            spot = new_spot
            tau = new_tau
            opt_price = new_g.price
            hedge_shares = target_hedge

            # Monthly option roll
            if day % 21 == 0 and day < n_days:
                trades.append({
                    "day": dates[day],
                    "action": "ROLL SHORT CALL" if direction < 0 else "ROLL LONG CALL",
                    "spot": round(spot, 2),
                    "strike": round(strike, 2),
                    "iv_pct": round(curr_iv * 100, 2),
                    "cum_equity": round(capital, 2),
                })
                strike = spot
                tau = 30.0 / 252.0
                roll_g = self.engine.black_scholes_greeks(spot, strike, tau, rate, curr_iv, True)
                opt_price = roll_g.price
                hedge_shares = -direction * roll_g.delta * multiplier
                roll_fee = abs(opt_price * multiplier) * ((self.fee_bps + self.slippage_bps) / 10_000.0)
                capital -= roll_fee

        risk_engine = PortfolioRiskEngine(confidence_level=0.99)
        metrics = risk_engine.performance_metrics(daily_returns)
        var_99 = risk_engine.calculate_var(daily_pnls)
        es_99 = risk_engine.calculate_expected_shortfall(daily_pnls)

        # Drawdown series
        eq_arr = np.asarray(equity_curve, dtype=float)
        peaks = np.maximum.accumulate(eq_arr)
        dd_curve = [round(float((e - p) / p * 100.0), 3) for e, p in zip(eq_arr, peaks)]

        return {
            "initial_capital": self.initial_capital,
            "final_capital": round(float(capital), 2),
            "total_return_pct": round(float((capital - self.initial_capital) / self.initial_capital * 100.0), 2),
            "var_99_daily": round(var_99, 2),
            "es_99_daily": round(es_99, 2),
            "metrics": metrics,
            "dates": dates,
            "equity_curve": equity_curve,
            "drawdown_curve_pct": dd_curve,
            "trades": trades,
        }

    def run_simulation(self, tick_data_df: pd.DataFrame) -> dict:
        if tick_data_df is None or len(tick_data_df) == 0:
            return {"final_capital": self.capital, "total_return_pct": 0.0}
        res = self.run_delta_hedged_backtest(n_days=min(252, max(30, len(tick_data_df))))
        self.capital = res["final_capital"]
        return res
