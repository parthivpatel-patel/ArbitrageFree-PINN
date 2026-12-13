import logging
import numpy as np
from scipy.optimize import least_squares

try:
    import quant_math
except ImportError:
    quant_math = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class StochasticVolatilityEngine:
    """
    Institutional Heston and SABR stochastic volatility calibration engine.
    Uses C++ `quant_math` analytical/semi-analytical kernels with SciPy Trust-Region
    Reflective (TRF) non-linear least squares optimization.
    """

    def __init__(self, model_type: str = "SABR"):
        self.model_type = model_type
        self.engine = quant_math.AnalyticalPricingEngine() if quant_math is not None else None
        logging.info(f"Initialized {self.model_type} stochastic volatility calibration engine.")

    def calibrate(
        self,
        strikes: np.ndarray,
        maturities: np.ndarray,
        market_vols: np.ndarray,
        spot: float = 100.0,
        rate: float = 0.05,
        beta: float = 0.5,
    ) -> dict:
        strikes = np.asarray(strikes, dtype=float)
        maturities = np.asarray(maturities, dtype=float)
        market_vols = np.asarray(market_vols, dtype=float)

        if self.engine is None:
            raise RuntimeError("C++ extension `quant_math` is not built. Run `python setup.py build_ext --inplace`.")

        if self.model_type.upper() == "SABR":
            return self._calibrate_sabr(strikes, maturities, market_vols, spot, rate, beta)
        elif self.model_type.upper() == "HESTON":
            return self._calibrate_heston(strikes, maturities, market_vols, spot, rate)
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

    def _calibrate_sabr(self, strikes, maturities, market_vols, spot, rate, beta) -> dict:
        forwards = spot * np.exp(rate * maturities)

        def residuals(params):
            alpha, rho, nu = params
            preds = np.array([
                self.engine.sabr_implied_vol(float(F), float(K), float(T), float(alpha), float(beta), float(rho), float(nu))
                for F, K, T in zip(forwards, strikes, maturities)
            ])
            return preds - market_vols

        x0 = np.array([0.20, -0.5, 0.40])
        bounds = ([1e-4, -0.999, 1e-4], [5.0, 0.999, 5.0])
        res = least_squares(residuals, x0, bounds=bounds, method="trf", max_nfev=200)
        rmse = float(np.sqrt(np.mean(res.fun ** 2)))
        return {
            "model": "SABR",
            "alpha": float(res.x[0]),
            "beta": float(beta),
            "rho": float(res.x[1]),
            "nu": float(res.x[2]),
            "rmse_vol": rmse,
            "converged": bool(res.success),
        }

    def _calibrate_heston(self, strikes, maturities, market_vols, spot, rate) -> dict:
        # Target market call prices from market_vols
        market_prices = np.array([
            self.engine.black_scholes_call(float(spot), float(K), float(T), float(rate), float(iv))
            for K, T, iv in zip(strikes, maturities, market_vols)
        ])

        def residuals(params):
            v0, kappa, theta, sigma_v, rho = params
            preds = np.array([
                self.engine.heston_call(float(spot), float(K), float(T), float(rate),
                                        float(v0), float(kappa), float(theta), float(sigma_v), float(rho))
                for K, T in zip(strikes, maturities)
            ])
            return preds - market_prices

        x0 = np.array([0.04, 2.0, 0.04, 0.35, -0.65])
        bounds = ([1e-4, 0.05, 1e-4, 0.05, -0.95], [1.0, 15.0, 1.0, 2.0, 0.95])
        res = least_squares(residuals, x0, bounds=bounds, method="trf", max_nfev=80)
        rmse = float(np.sqrt(np.mean(res.fun ** 2)))
        return {
            "model": "Heston",
            "v0": float(res.x[0]),
            "kappa": float(res.x[1]),
            "theta": float(res.x[2]),
            "sigma": float(res.x[3]),
            "rho": float(res.x[4]),
            "rmse_price": rmse,
            "converged": bool(res.success),
        }
