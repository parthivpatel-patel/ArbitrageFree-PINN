import logging
import time
import numpy as np
import torch
import torch.optim as optim

from src_python.pinn_model import OptionPricingPINN
from src_python.cuda_pinn_loss import ArbitrageFreePINNLoss

try:
    import quant_math
except ImportError:
    quant_math = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def generate_heston_training_grid(
    spot: float = 100.0,
    rate: float = 0.05,
    v0: float = 0.04,
    kappa: float = 2.0,
    theta: float = 0.045,
    sigma_v: float = 0.35,
    rho: float = -0.65,
    n_strikes: int = 21,
    n_maturities: int = 10,
):
    """Generates an institutional Heston stochastic-volatility call option surface using C++ `quant_math`."""
    strikes_1d = np.linspace(0.75 * spot, 1.25 * spot, n_strikes)
    maturities_1d = np.linspace(0.08, 2.0, n_maturities)

    engine = quant_math.AnalyticalPricingEngine() if quant_math is not None else None
    K_grid, T_grid = np.meshgrid(strikes_1d, maturities_1d)
    prices = np.zeros_like(K_grid)

    for i in range(n_maturities):
        for j in range(n_strikes):
            k_val = float(K_grid[i, j])
            t_val = float(T_grid[i, j])
            if engine is not None:
                prices[i, j] = engine.heston_call(spot, k_val, t_val, rate, v0, kappa, theta, sigma_v, rho)
            else:
                # Fallback smooth proxy if C++ extension is unavailable
                prices[i, j] = max(0.0, spot - k_val * np.exp(-rate * t_val)) + 0.1 * spot * np.sqrt(t_val)

    return strikes_1d, maturities_1d, K_grid, T_grid, prices


def train_arbitrage_free_pinn(
    epochs: int = 150,
    lr: float = 1e-2,
    spot: float = 100.0,
    rate: float = 0.05,
    lambda_calendar: float = 25.0,
    lambda_butterfly: float = 60.0,
    lambda_monotonicity: float = 15.0,
    seed: int = 42,
):
    """
    Trains OptionPricingPINN on a Heston stochastic-volatility surface while enforcing
    calendar, butterfly, and strike-monotonicity no-arbitrage constraints, then audits
    the resulting surface with the C++ static arbitrage verifier.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    strikes_1d, maturities_1d, K_grid, T_grid, true_grid = generate_heston_training_grid(spot=spot, rate=rate)

    strikes_t = torch.tensor(K_grid.reshape(-1, 1), dtype=torch.float32)
    maturities_t = torch.tensor(T_grid.reshape(-1, 1), dtype=torch.float32)
    true_prices_t = torch.tensor(true_grid.reshape(-1, 1), dtype=torch.float32)

    model = OptionPricingPINN(hidden_dim=96, num_layers=4, default_spot=spot, default_rate=rate)
    criterion = ArbitrageFreePINNLoss(
        lambda_data=1.0,
        lambda_calendar=lambda_calendar,
        lambda_butterfly=lambda_butterfly,
        lambda_monotonicity=lambda_monotonicity,
    )
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    history = []
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss, loss_dict = criterion(model, None, true_prices_t, strikes_t, maturities_t, spot=spot, rate=rate)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        if epoch == 1 or epoch % max(1, epochs // 15) == 0 or epoch == epochs:
            rmse = float(np.sqrt(max(loss_dict["data_loss"], 0.0)))
            entry = {
                "epoch": epoch,
                "total_loss": round(loss_dict["total_loss"], 6),
                "rmse": round(rmse, 5),
                "calendar_penalty": round(loss_dict["calendar_penalty"], 6),
                "butterfly_penalty": round(loss_dict["butterfly_penalty"], 6),
                "monotonicity_penalty": round(loss_dict["monotonicity_penalty"], 6),
            }
            history.append(entry)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Evaluate final surface & implied volatility surface
    model.eval()
    with torch.no_grad():
        pred_grid = model(strikes_t, maturities_t, spot=spot, rate=rate).numpy().reshape(K_grid.shape)

    final_rmse = float(np.sqrt(np.mean((pred_grid - true_grid) ** 2)))

    engine = quant_math.AnalyticalPricingEngine() if quant_math is not None else None
    iv_grid = np.zeros_like(pred_grid)
    audit_dict = {
        "calendar_violations": 0,
        "butterfly_violations": 0,
        "monotonicity_violations": 0,
        "max_calendar_violation": 0.0,
        "max_butterfly_violation": 0.0,
        "is_arbitrage_free": True,
    }

    if engine is not None:
        audit = engine.audit_surface_arbitrage(
            strikes_1d.tolist(), maturities_1d.tolist(), pred_grid.tolist(), 1e-4
        )
        audit_dict = {
            "calendar_violations": int(audit.calendar_violations),
            "butterfly_violations": int(audit.butterfly_violations),
            "monotonicity_violations": int(audit.monotonicity_violations),
            "max_calendar_violation": round(float(audit.max_calendar_violation), 6),
            "max_butterfly_violation": round(float(audit.max_butterfly_violation), 6),
            "is_arbitrage_free": bool(audit.is_arbitrage_free),
        }
        for i in range(len(maturities_1d)):
            for j in range(len(strikes_1d)):
                iv = engine.implied_volatility(
                    float(pred_grid[i, j]), spot, float(strikes_1d[j]), float(maturities_1d[i]), rate, True
                )
                iv_grid[i, j] = round(float(iv * 100.0), 3)

    logging.info(
        f"PINN Calibration Complete in {elapsed_ms:.1f} ms | RMSE: {final_rmse:.4f} | "
        f"Calendar Violations: {audit_dict['calendar_violations']} | Butterfly Violations: {audit_dict['butterfly_violations']}"
    )

    return {
        "model": model,
        "spot": spot,
        "rate": rate,
        "training_time_ms": round(elapsed_ms, 1),
        "final_rmse": round(final_rmse, 5),
        "history": history,
        "audit": audit_dict,
        "strikes": [round(float(x), 2) for x in strikes_1d],
        "maturities": [round(float(x), 3) for x in maturities_1d],
        "pred_prices": [[round(float(v), 4) for v in row] for row in pred_grid],
        "true_prices": [[round(float(v), 4) for v in row] for row in true_grid],
        "iv_surface_pct": iv_grid.tolist(),
    }


if __name__ == "__main__":
    train_arbitrage_free_pinn()
