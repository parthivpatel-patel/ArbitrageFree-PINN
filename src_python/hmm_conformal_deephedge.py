import math
import numpy as np
import torch
import torch.nn as nn

import quant_math
from src_python.live_market_data import MARKET_DATA_HUB


def fit_3state_gaussian_hmm(symbol: str = "SPY", prefer_live: bool = True) -> dict:
    """
    3-State Gaussian Hidden Markov Model (Baum-Welch EM in pure NumPy) on (Returns, Realized Vol):
      - State 0: CALM EXPANSION (low vol, positive drift)
      - State 1: CHOPPY TRANSITION (medium vol)
      - State 2: VOLATILITY CRISIS (high vol, negative skew)
    Outputs live posterior state probabilities, next-day crisis transition probability,
    and full 3x3 Markov transition matrix.
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    d = MARKET_DATA_HUB.get_ohlcv(symbol.upper(), n_days=252)
    closes = d["close"]
    rets = np.diff(np.log(closes))

    # 2D observations: [daily return, 10-day rolling realized vol]
    obs = []
    for t in range(10, len(rets)):
        rv10 = float(np.std(rets[t - 10 : t + 1], ddof=1) * math.sqrt(252.0))
        obs.append([rets[t] * 100.0, rv10 * 100.0])
    X = np.array(obs, dtype=float)  # [T x 2]
    T = len(X)
    K = 3

    # Initialize 3 states sorted by volatility quantiles
    q33, q66 = np.percentile(X[:, 1], [33, 66])
    means = np.array([
        [0.08, max(8.0, q33 * 0.85)],
        [0.00, 0.5 * (q33 + q66)],
        [-0.15, max(22.0, q66 * 1.25)],
    ])
    vars_ = np.array([
        [0.8, 8.0],
        [1.5, 18.0],
        [4.0, 45.0],
    ])
    A = np.array([
        [0.92, 0.06, 0.02],
        [0.08, 0.84, 0.08],
        [0.03, 0.12, 0.85],
    ])
    pi = np.array([0.5, 0.35, 0.15])

    def _gauss_ll(x, mu, v):
        return -0.5 * np.sum(np.log(2.0 * math.pi * v) + ((x - mu) ** 2) / v, axis=-1)

    gamma = np.full((T, K), 1.0 / K)
    # 18 Baum-Welch EM iterations (fast & stable)
    for _ in range(18):
        B = np.zeros((T, K))
        for k in range(K):
            ll = _gauss_ll(X, means[k], np.maximum(vars_[k], 0.25))
            B[:, k] = np.exp(np.clip(ll, -40.0, 0.0)) + 1e-12

        # Scaled forward pass
        alpha = np.zeros((T, K))
        scale = np.zeros(T)
        alpha[0] = pi * B[0]
        scale[0] = np.sum(alpha[0]) + 1e-12
        alpha[0] /= scale[0]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ A) * B[t]
            scale[t] = np.sum(alpha[t]) + 1e-12
            alpha[t] /= scale[t]

        # Scaled backward pass
        beta = np.zeros((T, K))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = (A @ (B[t + 1] * beta[t + 1])) / scale[t + 1]

        gamma = alpha * beta
        gamma /= np.sum(gamma, axis=1, keepdims=True) + 1e-12

        # Transition counts xi
        xi_sum = np.zeros((K, K))
        for t in range(T - 1):
            num = np.outer(alpha[t], B[t + 1] * beta[t + 1]) * A
            xi_sum += num / (np.sum(num) + 1e-12)

        pi = gamma[0]
        A = (xi_sum + 0.05) / (np.sum(xi_sum + 0.05, axis=1, keepdims=True))
        for k in range(K):
            w = gamma[:, k]
            w_sum = float(np.sum(w)) + 1e-9
            means[k] = (w @ X) / w_sum
            diff = X - means[k]
            vars_[k] = np.maximum(0.35, (w @ (diff ** 2)) / w_sum)

    # Sort states by learned realized-vol mean so 0=Calm, 1=Transition, 2=Crisis
    order = np.argsort(means[:, 1])
    means = means[order]
    A = A[order][:, order]
    gamma = gamma[:, order]

    names = ["CALM_EXPANSION", "CHOPPY_TRANSITION", "VOLATILITY_CRISIS"]
    post_now = gamma[-1]
    next_day = post_now @ A
    curr_idx = int(np.argmax(post_now))

    return {
        "symbol": symbol.upper(),
        "source": d["source"],
        "current_regime": names[curr_idx],
        "posterior_probs_pct": {names[i]: round(float(post_now[i] * 100.0), 1) for i in range(K)},
        "next_day_probs_pct": {names[i]: round(float(next_day[i] * 100.0), 1) for i in range(K)},
        "state_vol_means_pct": {names[i]: round(float(means[i, 1]), 1) for i in range(K)},
        "transition_matrix": [[round(float(v), 3) for v in row] for row in A],
    }


def compute_conformal_sl_pt(symbol: str = "NVDA", alpha_90: float = 0.10, prefer_live: bool = True) -> dict:
    """
    Split Conformal Prediction (Distribution-Free Finite-Sample Uncertainty Quantification):
      - Calibrates non-conformity residuals |y_actual - y_pred| on a strictly causal calibration set
        for 5-day forward returns.
      - Guarantees finite-sample 90% and 95% coverage bands -> Conformal Stop-Loss & Profit Target!
    """
    MARKET_DATA_HUB.prefer_live = prefer_live
    d = MARKET_DATA_HUB.get_ohlcv(symbol.upper(), n_days=220)
    closes = d["close"]
    spot = float(closes[-1])

    # Simple causal 5d momentum predictor + calibration residuals
    resids = []
    for t in range(25, len(closes) - 5):
        pred_ret = 0.25 * (closes[t] / closes[t - 20] - 1.0)
        actual_ret = closes[t + 5] / closes[t] - 1.0
        resids.append(abs(actual_ret - pred_ret))

    resids_arr = np.sort(np.asarray(resids, dtype=float))
    n_cal = len(resids_arr)
    q90 = float(resids_arr[min(n_cal - 1, int(math.ceil((1.0 - alpha_90) * (n_cal + 1))) - 1)])
    q95 = float(resids_arr[min(n_cal - 1, int(math.ceil(0.95 * (n_cal + 1))) - 1)])

    pred_now = 0.25 * (closes[-1] / closes[-21] - 1.0)
    center_px = spot * (1.0 + pred_now)

    return {
        "symbol": symbol.upper(),
        "spot": round(spot, 2),
        "calibration_samples": n_cal,
        "point_forecast_5d": round(center_px, 2),
        "conformal_90_low": round(spot * (1.0 + pred_now - q90), 2),
        "conformal_90_high": round(spot * (1.0 + pred_now + q90), 2),
        "conformal_95_low": round(spot * (1.0 + pred_now - q95), 2),
        "conformal_95_high": round(spot * (1.0 + pred_now + q95), 2),
        "radius_90_pct": round(q90 * 100.0, 2),
        "radius_95_pct": round(q95 * 100.0, 2),
    }


class _DeepHedgePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 24),
            nn.SiLU(),
            nn.Linear(24, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
            nn.Sigmoid(),
        )

    def forward(self, log_m, tau, prev_delta):
        return self.net(torch.cat([log_m, tau, prev_delta], dim=-1))


def run_deep_hedging_cvar_benchmark(
    spot0: float = 100.0,
    strike: float = 100.0,
    maturity: float = 30.0 / 365.0,
    vol: float = 0.25,
    tx_cost_bps: float = 10.0,
    epochs: int = 35,
) -> dict:
    """
    Deep Hedging (Bühler, Gonon, Teichmann, Wood 2019 — J.P. Morgan AI Research):
      - Trains a PyTorch recurrent policy network delta_theta(log(S/K), tau, prev_delta)
        to hedge a short European call option under realistic proportional transaction costs
        by directly minimizing 95% CVaR (Expected Shortfall).
      - Benchmarks Deep Hedging CVaR & Transaction Costs vs. Classical Black-Scholes Delta Hedging.
    """
    torch.manual_seed(42)
    n_paths = 320
    n_steps = 12
    dt = maturity / n_steps
    cost_rate = tx_cost_bps / 10_000.0

    # Simulate GBM price paths [n_paths x (n_steps + 1)]
    z = torch.randn(n_paths, n_steps)
    log_rets = (-0.5 * vol * vol) * dt + vol * math.sqrt(dt) * z
    log_paths = torch.cat([torch.zeros(n_paths, 1), torch.cumsum(log_rets, dim=1)], dim=1)
    S_paths = spot0 * torch.exp(log_paths)
    payoff = torch.relu(S_paths[:, -1] - strike)

    cpp = quant_math.AnalyticalPricingEngine()
    init_premium = cpp.black_scholes_call(spot0, strike, maturity, 0.0, vol)

    # 1. Classical Black-Scholes Delta Hedging baseline under transaction costs
    bs_hedge_pnl = torch.zeros(n_paths)
    bs_tx_cost = torch.zeros(n_paths)
    prev_d_bs = torch.zeros(n_paths)
    for t in range(n_steps):
        tau = max(1e-5, maturity - t * dt)
        s_t = S_paths[:, t]
        d1 = (torch.log(s_t / strike) + 0.5 * vol * vol * tau) / (vol * math.sqrt(tau))
        delta_bs = 0.5 * (1.0 + torch.erf(d1 / math.sqrt(2.0)))
        bs_tx_cost += torch.abs(delta_bs - prev_d_bs) * s_t * cost_rate
        bs_hedge_pnl += delta_bs * (S_paths[:, t + 1] - s_t)
        prev_d_bs = delta_bs

    bs_terminal_pnl = init_premium + bs_hedge_pnl - payoff - bs_tx_cost

    # 2. Train PyTorch Deep Hedging Network minimizing 95% CVaR (Expected Shortfall)
    policy = _DeepHedgePolicy()
    opt = torch.optim.Adam(policy.parameters(), lr=1.5e-2)

    for _ in range(epochs):
        opt.zero_grad()
        nn_hedge_pnl = torch.zeros(n_paths)
        nn_tx_cost = torch.zeros(n_paths)
        prev_d = torch.zeros(n_paths, 1)
        for t in range(n_steps):
            tau_val = max(1e-5, maturity - t * dt)
            s_t = S_paths[:, t : t + 1]
            log_m = torch.log(s_t / strike)
            tau_t = torch.full_like(s_t, tau_val * 10.0)
            delta_nn = policy(log_m, tau_t, prev_d)
            nn_tx_cost += (torch.abs(delta_nn - prev_d) * s_t * cost_rate).squeeze(-1)
            nn_hedge_pnl += delta_nn.squeeze(-1) * (S_paths[:, t + 1] - S_paths[:, t])
            prev_d = delta_nn

        term_pnl = init_premium + nn_hedge_pnl - payoff - nn_tx_cost
        losses = -term_pnl
        k_tail = max(1, int(0.05 * n_paths))
        cvar_95 = torch.mean(torch.topk(losses, k_tail).values)
        cvar_95.backward()
        opt.step()

    with torch.no_grad():
        nn_hedge_pnl = torch.zeros(n_paths)
        nn_tx_cost = torch.zeros(n_paths)
        prev_d = torch.zeros(n_paths, 1)
        for t in range(n_steps):
            tau_val = max(1e-5, maturity - t * dt)
            s_t = S_paths[:, t : t + 1]
            delta_nn = policy(torch.log(s_t / strike), torch.full_like(s_t, tau_val * 10.0), prev_d)
            nn_tx_cost += (torch.abs(delta_nn - prev_d) * s_t * cost_rate).squeeze(-1)
            nn_hedge_pnl += delta_nn.squeeze(-1) * (S_paths[:, t + 1] - S_paths[:, t])
            prev_d = delta_nn
        nn_terminal_pnl = init_premium + nn_hedge_pnl - payoff - nn_tx_cost

    def _cvar95(pnl_t):
        losses = -pnl_t
        k = max(1, int(0.05 * len(losses)))
        return round(float(torch.mean(torch.topk(losses, k).values).item()), 4)

    bs_cvar = _cvar95(bs_terminal_pnl)
    nn_cvar = _cvar95(nn_terminal_pnl)
    bs_cost = round(float(torch.mean(bs_tx_cost).item()), 4)
    nn_cost = round(float(torch.mean(nn_tx_cost).item()), 4)

    return {
        "tx_cost_bps": tx_cost_bps,
        "bs_cvar_95": bs_cvar,
        "deep_hedge_cvar_95": nn_cvar,
        "cvar_improvement_pct": round((bs_cvar - nn_cvar) / max(bs_cvar, 1e-6) * 100.0, 1),
        "bs_avg_tx_cost": bs_cost,
        "deep_hedge_avg_tx_cost": nn_cost,
        "tx_cost_savings_pct": round((bs_cost - nn_cost) / max(bs_cost, 1e-6) * 100.0, 1),
    }
