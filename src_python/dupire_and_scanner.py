import time
import numpy as np
import torch
import torch.optim as optim

import quant_math
from src_python.pinn_model import OptionPricingPINN
from src_python.cuda_pinn_loss import ArbitrageFreePINNLoss
from src_python.live_market_data import MARKET_DATA_HUB


def calibrate_live_chain_and_scan(
    symbol: str = "SPY",
    epochs: int = 120,
    prefer_live: bool = True,
) -> dict:
    """
    1. Fetches live options chain (bid/ask/strike/expiry/IV/OI) via free Yahoo Finance API (or fallback).
    2. Calibrates Arbitrage-Free PINN directly to the live mid-prices.
    3. Extracts Dupire Local Volatility surface sigma_loc(K, T) via PyTorch autograd.
    4. Audits static no-arbitrage via C++17 `quant_math`.
    5. Scans live contracts for mispricings (PINN Fair Value vs. live Bid/Ask).
    """
    t0 = time.perf_counter()
    MARKET_DATA_HUB.prefer_live = prefer_live
    chain = MARKET_DATA_HUB.get_options_chain(symbol, max_expiries=4)
    contracts = chain["contracts"]
    spot = float(chain["spot"])
    rate = float(chain["rate"])

    strikes_np = np.array([c["strike"] for c in contracts], dtype=np.float32)
    mats_np = np.array([c["maturity"] for c in contracts], dtype=np.float32)
    mids_np = np.array([c["mid"] for c in contracts], dtype=np.float32)

    strikes_t = torch.tensor(strikes_np).unsqueeze(-1)
    mats_t = torch.tensor(mats_np).unsqueeze(-1)
    mids_t = torch.tensor(mids_np).unsqueeze(-1)

    torch.manual_seed(42)
    model = OptionPricingPINN(hidden_dim=64, num_layers=4, default_spot=spot, default_rate=rate)
    criterion = ArbitrageFreePINNLoss(lambda_data=1.0, lambda_calendar=25.0, lambda_butterfly=60.0, lambda_monotonicity=15.0)
    optimizer = optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    for _ in range(epochs):
        optimizer.zero_grad()
        loss, _ = criterion(model, None, mids_t, strikes_t, mats_t, spot=spot, rate=rate)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

    model.eval()
    cpp = quant_math.AnalyticalPricingEngine()

    # Extract Dupire Local Volatility on a clean 2D grid
    grid_k = np.linspace(0.84 * spot, 1.16 * spot, 17)
    grid_t = np.linspace(0.10, max(0.8, float(np.max(mats_np))), 8)
    K_mesh, T_mesh = np.meshgrid(grid_k, grid_t)

    k_flat = torch.tensor(K_mesh.reshape(-1, 1), dtype=torch.float32, requires_grad=True)
    t_flat = torch.tensor(T_mesh.reshape(-1, 1), dtype=torch.float32, requires_grad=True)
    c_flat = model(k_flat, t_flat, spot=spot, rate=rate)
    ones = torch.ones_like(c_flat)

    dC_dT = torch.autograd.grad(c_flat, t_flat, grad_outputs=ones, create_graph=False, retain_graph=True)[0]
    dC_dK = torch.autograd.grad(c_flat, k_flat, grad_outputs=ones, create_graph=True, retain_graph=True)[0]
    d2C_dK2 = torch.autograd.grad(dC_dK, k_flat, grad_outputs=ones, create_graph=False, retain_graph=False)[0]

    # Dupire formula: sigma_loc^2 = (dC/dT + r*K*dC/dK) / (0.5 * K^2 * d2C/dK2)
    numer = (dC_dT + rate * k_flat * dC_dK).detach().numpy()
    denom = (0.5 * (k_flat ** 2) * d2C_dK2).detach().numpy()
    var_loc = np.where(denom > 1e-6, numer / np.maximum(denom, 1e-6), 0.04)
    local_vol_pct = np.clip(np.sqrt(np.clip(var_loc, 0.0025, 2.25)) * 100.0, 5.0, 150.0).reshape(K_mesh.shape)

    call_grid = c_flat.detach().numpy().reshape(K_mesh.shape)
    audit = cpp.audit_surface_arbitrage(grid_k.tolist(), grid_t.tolist(), call_grid.tolist(), 1e-3)

    # Scan every contract in the live chain against PINN fair value
    with torch.no_grad():
        fair_preds = model(strikes_t, mats_t, spot=spot, rate=rate).squeeze(-1).numpy()

    opportunities = []
    for c, fair in zip(contracts, fair_preds):
        fair = float(fair)
        bid, ask, mid = c["bid"], c["ask"], c["mid"]
        fair_iv = cpp.implied_volatility(fair, spot, c["strike"], c["maturity"], rate, True) * 100.0
        vol_edge_pts = fair_iv - c["market_iv_pct"]

        if fair > ask + 0.05:
            signal = "BUY CALL (CHEAP VOL)"
            dollar_edge = fair - ask
        elif fair < bid - 0.05:
            signal = "SELL CALL (RICH VOL)"
            dollar_edge = bid - fair
        else:
            signal = "FAIR"
            dollar_edge = 0.0

        if signal != "FAIR":
            opportunities.append({
                "symbol": symbol,
                "expiry": c["expiry"],
                "strike": c["strike"],
                "maturity": c["maturity"],
                "bid": bid,
                "ask": ask,
                "pinn_fair": round(fair, 2),
                "market_iv_pct": c["market_iv_pct"],
                "pinn_iv_pct": round(fair_iv, 2),
                "vol_edge_pts": round(vol_edge_pts, 2),
                "dollar_edge": round(dollar_edge, 2),
                "volume": c["volume"],
                "open_interest": c["open_interest"],
                "signal": signal,
            })

    opportunities.sort(key=lambda x: x["dollar_edge"], reverse=True)
    rmse = float(np.sqrt(np.mean((fair_preds - mids_np) ** 2)))

    return {
        "symbol": symbol,
        "spot": spot,
        "chain_source": chain["source"],
        "total_contracts": len(contracts),
        "pinn_rmse": round(rmse, 4),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "audit": {
            "calendar_violations": int(audit.calendar_violations),
            "butterfly_violations": int(audit.butterfly_violations),
            "monotonicity_violations": int(audit.monotonicity_violations),
            "is_arbitrage_free": bool(audit.is_arbitrage_free),
        },
        "dupire_surface": {
            "strikes": [round(float(x), 2) for x in grid_k],
            "maturities": [round(float(x), 3) for x in grid_t],
            "local_vol_pct": [[round(float(v), 2) for v in row] for row in local_vol_pct],
        },
        "opportunities": opportunities[:15],
    }
