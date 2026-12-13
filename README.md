# ArbitrageFree-PINN v3.0 — Institutional Live Quantitative Pricing, Volatility Surface & Alpha Platform

A full-stack institutional quantitative finance platform inspired by multi-strategy and market-making desks (Citadel, Two Sigma, HRT, Jane Street), combining **live free market data APIs**, a **C++17 (`pybind11`) multi-core pricing & American PDE engine**, **PyTorch Arbitrage-Free PINNs + Dupire Local Vol**, a **Multi-Factor Alpha Desk (Entry / SL / PT / Half-Kelly)**, **Purged Walk-Forward Validation**, **Ledoit-Wolf Beta-Neutral Portfolio Optimization**, and a **SQLite Paper-Trading OMS/EMS with Pre-Trade Risk Kill-Switch**.

---

## Institutional Architecture (6 Integrated Desks)

1. **Live Free-API Market Data Hub ([`src_python/live_market_data.py`](src_python/live_market_data.py))**
   - Live equity OHLCV (`yfinance`, Yahoo Finance Chart v8 REST, Stooq CSV)
   - Live options chains with real Bid / Ask / Implied Volatility / Volume / Open Interest
   - Live financial news headlines (Yahoo Finance RSS) & earnings calendar with TTL caching and Heston stochastic-volatility offline fallback

2. **C++17 Multi-Core Quantitative Engine ([`src_cpp/pricing_engine.cpp`](src_cpp/pricing_engine.cpp) -> `quant_math`)**
   - **American Option Pricer** via Crank-Nicolson Finite-Difference PDE + Projected SOR (PSOR) early-exercise boundary
   - **Multi-Core `std::thread` GIL-Free Parallel Batch Pricer** (`parallel_batch_black_scholes`) pricing 50,000+ options in milliseconds
   - European Black-Scholes Call/Put & full 1st/2nd-order Greeks (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`, `Vanna`, `Volga`)
   - Safeguarded Newton-Raphson + bisection Implied Volatility solver
   - Heston (1993) Little Heston Trap semi-analytical pricer & Hagan et al. (2002) SABR implied volatility
   - C++ static no-arbitrage surface auditor (calendar, butterfly, strike monotonicity)

3. **Live Options Chain PINN, Dupire Local Vol & Vol Arbitrage Scanner ([`src_python/dupire_and_scanner.py`](src_python/dupire_and_scanner.py), [`src_python/pinn_model.py`](src_python/pinn_model.py), [`src_python/cuda_pinn_loss.py`](src_python/cuda_pinn_loss.py))**
   - Calibrates `OptionPricingPINN` directly to live options chains with static no-arbitrage penalties
   - Extracts exact **Dupire Local Volatility** $\sigma_{\text{loc}}(K, T)$ via PyTorch autograd
   - Flags live rich/cheap option contracts comparing PINN fair value against live Bid/Ask spreads

4. **Systematic Live Alpha Desk + News Sentiment & Earnings Blackout ([`src_python/alpha_engine.py`](src_python/alpha_engine.py), [`src_python/nlp_extractor.py`](src_python/nlp_extractor.py))**
   - 5-factor model: Risk-Adjusted Momentum (TSMOM), Mean-Reversion Z-Score & RSI, Volatility Risk Premium (IV − RV), Order-Flow Volume, and Live RSS News Sentiment
   - Outputs exact **Entry Price & Timing**, **ATR Stop-Loss (SL)**, **Profit Targets (PT1 / PT2)**, **Risk:Reward**, **Half-Kelly Share Sizing**, and automatic **Earnings Blackout** size reduction

5. **Purged Walk-Forward Alpha Backtester & Ledoit-Wolf Portfolio Optimizer ([`src_python/walkforward_alpha.py`](src_python/walkforward_alpha.py), [`src_python/portfolio_optimizer.py`](src_python/portfolio_optimizer.py))**
   - Strict zero-look-ahead walk-forward simulation reporting **Information Coefficient (IC)**, **Rank IC**, **Alpha Decay (1d/5d/10d/20d)**, **Deflated Sharpe**, **Win Rate**, and **Profit Factor**
   - **Ledoit-Wolf Shrinkage Covariance** + convex optimization supporting **Beta-Neutral Long/Short**, **Risk Parity (ERC)**, and **Max-Sharpe** modes with correlation matrix & MCTR

6. **Paper-Trading OMS/EMS & Pre-Trade Risk Kill-Switch ([`src_python/oms_engine.py`](src_python/oms_engine.py))**
   - Persistent SQLite blotter, TWAP child-order slicing, Fat-Finger Price Collar (`±3.5%`), Single-Name Concentration Cap (`15%`), Gross Leverage Cap (`1.5x`), and Daily Max-Loss Kill-Switch

---

## Quick Start

```bash
# 1. Install dependencies & compile C++17 extension
pip install torch numpy scipy pandas scikit-learn yfinance fastapi uvicorn pybind11 pytest matplotlib
python3 setup.py build_ext --inplace

# 2. Run full 16-test institutional suite
PYTHONPATH=. pytest -v tests/

# 3. Launch 6-Desk Live Institutional Quant Terminal
PYTHONPATH=. uvicorn src_python.api_server:app --host 0.0.0.0 --port 8000
```

### Web Deployment (Render / Railway / Fly.io / Docker)
- **Render (1-Click Blueprint):** Connect this repo on Render using the included [`render.yaml`](render.yaml) and add your API keys (`APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`, `FRED_API_KEY`, `FINNHUB_API_KEY`, `POLYGON_API_KEY`, etc.) in Render's **Environment Variables** tab.
- **Docker:**
  ```bash
  docker build -t arbitragefree-pinn .
  docker run -p 8000:8000 --env-file .env arbitragefree-pinn
  ```

> **Disclaimer:** Quantitative research and systematic modeling platform. Financial markets are stochastic and subject to liquidity/regime shocks; no model is 100% accurate or guarantees future profits.