import math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from scipy.sparse.csgraph import minimum_spanning_tree

import quant_math
from src_python.live_market_data import INSTITUTIONAL_UNIVERSE, MARKET_DATA_HUB
from src_python.train_pinn import train_arbitrage_free_pinn


def compute_rmt_marchenko_pastur_and_mst(prefer_live: bool = True) -> dict:
    """
    Econophysics & Random Matrix Theory (RMT) Portfolio Denoising (Bouchaud / Laloux et al.):
      - Computes empirical correlation matrix eigenvalues across the 12-asset US universe.
      - Computes the exact Marchenko-Pastur theoretical random-noise bounds [lambda_-, lambda_+].
      - Clips noise eigenvalues <= lambda_+ to their trace-preserving mean, isolating true
        Market & Sector eigenmodes.
      - Builds the Mantegna Correlation Distance Minimum Spanning Tree (MST) to identify
        systemic contagion hubs.
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    symbols = [s["symbol"] for s in INSTITUTIONAL_UNIVERSE]

    def _fetch(sym: str):
        return sym, MARKET_DATA_HUB.get_ohlcv(sym, n_days=252)["close"]

    closes = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for sym, c in pool.map(_fetch, symbols):
            closes[sym] = c
    min_len = min(len(closes[s]) for s in symbols)

    R = np.column_stack([np.diff(np.log(closes[s][-min_len:])) for s in symbols])
    T, N = R.shape
    q = N / float(max(1, T))

    # Empirical correlation matrix
    corr = np.corrcoef(R, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    eigvals, eigvecs = np.linalg.eigh(corr)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    # Marchenko-Pastur noise bounds (sigma^2 = 1 for correlation matrix)
    lambda_plus = (1.0 + math.sqrt(q)) ** 2
    lambda_minus = (1.0 - math.sqrt(q)) ** 2

    signal_mask = eigvals > lambda_plus
    n_signal = int(np.sum(signal_mask))
    n_noise = N - n_signal
    variance_explained_signal = float(np.sum(eigvals[signal_mask]) / np.sum(eigvals) * 100.0) if n_signal > 0 else 0.0

    # Clip noise eigenvalues (trace-preserving RMT denoising)
    denoised_eigs = eigvals.copy()
    if n_noise > 0:
        denoised_eigs[~signal_mask] = float(np.mean(eigvals[~signal_mask]))

    # Mantegna Correlation Distance d_ij = sqrt(2 * (1 - rho_ij)) -> Minimum Spanning Tree
    dist = np.sqrt(np.clip(2.0 * (1.0 - corr), 0.0, 4.0))
    mst = minimum_spanning_tree(dist).toarray()
    edges = []
    degree = {s: 0 for s in symbols}
    for i in range(N):
        for j in range(N):
            if mst[i, j] > 0:
                edges.append({
                    "source": symbols[i],
                    "target": symbols[j],
                    "distance": round(float(mst[i, j]), 3),
                    "correlation": round(float(corr[i, j]), 3),
                })
                degree[symbols[i]] += 1
                degree[symbols[j]] += 1

    hubs = sorted(
        [{"symbol": s, "degree": d} for s, d in degree.items()],
        key=lambda x: x["degree"],
        reverse=True,
    )

    return {
        "T_days": T,
        "N_assets": N,
        "q_ratio": round(q, 4),
        "lambda_minus": round(lambda_minus, 3),
        "lambda_plus": round(lambda_plus, 3),
        "signal_eigenmodes": n_signal,
        "noise_eigenmodes": n_noise,
        "signal_variance_pct": round(variance_explained_signal, 1),
        "raw_eigenvalues": [round(float(v), 3) for v in eigvals],
        "denoised_eigenvalues": [round(float(v), 3) for v in denoised_eigs],
        "contagion_hubs": hubs[:5],
        "mst_edges": edges,
    }


def compute_almgren_chriss_schedule(
    total_shares: int = 50000,
    spot: float = 150.0,
    daily_vol: float = 0.022,
    risk_aversion_lambda: float = 2e-6,
    temp_impact_eta: float = 2.5e-6,
    n_intervals: int = 12,
) -> dict:
    """
    Almgren-Chriss (2000) Optimal Execution Trajectory solving the stochastic control PDE:
      x(t) = X * sinh(kappa * (T - t)) / sinh(kappa * T),   kappa = sqrt(lambda * sigma^2 / eta)
    Compares Optimal Front-Loaded Execution against naive linear TWAP slicing.
    """
    X = float(total_shares)
    T = 1.0  # 1 trading session
    sigma_dollar = spot * daily_vol
    kappa = math.sqrt(max(1e-8, risk_aversion_lambda * (sigma_dollar ** 2) / max(temp_impact_eta, 1e-10)))

    times = np.linspace(0.0, T, n_intervals + 1)
    if kappa * T < 1e-4:
        ac_inventory = X * (1.0 - times / T)
    else:
        ac_inventory = X * np.sinh(kappa * (T - times)) / math.sinh(kappa * T)

    twap_inventory = X * (1.0 - times / T)
    ac_trades = -np.diff(ac_inventory)
    twap_trades = -np.diff(twap_inventory)

    # Expected temporary impact cost + variance penalty comparison
    dt = T / n_intervals
    ac_impact_usd = float(np.sum(temp_impact_eta * (ac_trades ** 2) / dt))
    twap_impact_usd = float(np.sum(temp_impact_eta * (twap_trades ** 2) / dt))
    ac_var_risk = float(np.sum((ac_inventory[:-1] ** 2) * (sigma_dollar ** 2) * dt))
    twap_var_risk = float(np.sum((twap_inventory[:-1] ** 2) * (sigma_dollar ** 2) * dt))
    risk_reduction_pct = (1.0 - math.sqrt(ac_var_risk) / max(math.sqrt(twap_var_risk), 1e-9)) * 100.0

    return {
        "total_shares": int(total_shares),
        "urgency_kappa": round(kappa, 3),
        "ac_impact_cost_usd": round(ac_impact_usd, 2),
        "twap_impact_cost_usd": round(twap_impact_usd, 2),
        "inventory_risk_reduction_pct": round(risk_reduction_pct, 1),
        "time_labels": [f"T+{int(t * 390)}m" for t in times],
        "ac_inventory": [round(float(v), 0) for v in ac_inventory],
        "twap_inventory": [round(float(v), 0) for v in twap_inventory],
        "ac_slice_shares": [int(round(v)) for v in ac_trades],
    }


def compute_breeden_litzenberger_tail_pdf(
    spot: float = 100.0,
    maturity: float = 0.25,
    rate: float = 0.045,
) -> dict:
    """
    Extracts the exact Risk-Neutral Probability Density Function p(K) = exp(rT) * d^2C/dK^2
    directly from our Fourier-Feature Arbitrage-Free PINN + Rough Bergomi skew comparison,
    and integrates market-implied tail crash / rally probabilities.
    """
    res = train_arbitrage_free_pinn(epochs=130, spot=spot, rate=rate)
    model = res["model"]
    model.eval()

    strikes_np = np.linspace(0.75 * spot, 1.25 * spot, 61)
    k_t = torch.tensor(strikes_np, dtype=torch.float32, requires_grad=True).unsqueeze(-1)
    t_t = torch.full_like(k_t, float(maturity))

    c = model(k_t, t_t, spot=spot, rate=rate)
    ones = torch.ones_like(c)
    dC_dK = torch.autograd.grad(c, k_t, grad_outputs=ones, create_graph=True, retain_graph=True)[0]
    d2C_dK2 = torch.autograd.grad(dC_dK, k_t, grad_outputs=ones, create_graph=False, retain_graph=False)[0]

    pdf = np.maximum(0.0, (math.exp(rate * maturity) * d2C_dK2.detach().squeeze().numpy()))
    area = float(np.trapezoid(pdf, strikes_np))
    if area > 1e-8:
        pdf = pdf / area

    def _prob(mask):
        if np.sum(mask) < 2:
            return 0.0
        return round(float(np.trapezoid(pdf[mask], strikes_np[mask]) * 100.0), 2)

    p_drop_5 = _prob(strikes_np <= 0.95 * spot)
    p_drop_10 = _prob(strikes_np <= 0.90 * spot)
    p_rally_5 = _prob(strikes_np >= 1.05 * spot)
    p_rally_10 = _prob(strikes_np >= 1.10 * spot)

    # Compare ATM Rough Bergomi (H=0.10) vs Classical Black-Scholes
    cpp = quant_math.AnalyticalPricingEngine()
    rb_call = cpp.rough_bergomi_call(spot, spot, maturity, rate, 0.04, 1.9, -0.75, 0.10, 2500, 20)
    bs_call = cpp.black_scholes_call(spot, spot, maturity, rate, 0.20)

    return {
        "spot": round(spot, 2),
        "maturity_yrs": round(maturity, 3),
        "pinn_rmse": res["final_rmse"],
        "arbitrage_free": res["audit"]["is_arbitrage_free"],
        "prob_drop_5pct": p_drop_5,
        "prob_drop_10pct": p_drop_10,
        "prob_rally_5pct": p_rally_5,
        "prob_rally_10pct": p_rally_10,
        "rough_bergomi_atm_call": round(rb_call, 4),
        "bs_atm_call": round(bs_call, 4),
        "strikes": [round(float(x), 2) for x in strikes_np],
        "density": [round(float(v), 5) for v in pdf],
    }
