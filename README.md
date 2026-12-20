# ArbitrageFree-PINN v18.0 — Institutional Quantitative Research, Derivatives & Execution Workstation

[![Tests](https://img.shields.io/badge/pytest-38%20passing-16C784?style=flat-square)](#verification)
[![C++17](https://img.shields.io/badge/C%2B%2B17-pybind11%20quant__math-D4AF37?style=flat-square)](#c17-quantitative-engine)
[![Desks](https://img.shields.io/badge/Workstation-19%20Live%20Desks-60A5FA?style=flat-square)](#19-institutional-desks)

**ArbitrageFree-PINN** is a full-stack institutional quantitative pricing, volatility surface, alpha generation, market microstructure, event-driven earnings, forensic accounting, and execution workstation built with a compiled **C++17 (`pybind11`)** quantitative kernel, **PyTorch Fourier-Feature PINN & Deep Hedging**, live multi-provider market feeds (**Alpaca IEX & Call+Put Options, FRED, Finnhub 133-Metric/Peers/News/Insider MSPR, Polygon, Alpha Vantage Earnings/Fundamentals, SEC EDGAR 10,354 US Symbols + US-GAAP XBRL CompanyFacts, 24/7 Kraken/Coinbase L2**), and a bespoke matte-obsidian & champagne-gold **FastAPI + Plotly + TradingView** terminal.

---

## Architecture & 19 Institutional Desks (`00` → `18`)

| Desk | Module / Release | Institutional Capability |
| :--- | :--- | :--- |
| **00** | `v13/v18` CIO Command Center | Unified 19-Desk Conviction Synthesizer (fusing Stacking ML + Forensics) + **6-Gate Safety Veto** + Friction-Realistic Event Backtester + 1-Click Firewall OMS Routing |
| **01** | `v2–v6` Alpha & Candlesticks | Multi-Factor Alpha + Ridge ML + 5m Intraday VWAP/ORB/RVOL + FRED Macro Gate + TradingView Candlesticks across **10,354 US Stocks/ETFs (`Ctrl+K`)** |
| **02** | `v4.0` Dealer GEX & Payoff | Dealer Gamma Exposure (GEX), Zero-Gamma Flip Level & 2D Options Payoff Matrix |
| **03** | `v3–v7` Dupire PINN & Vol Arb | Fourier-Feature Arbitrage-Free PINN + Dupire Local Volatility + Live Options Scanner |
| **04** | `v5.0` Stat-Arb Cointegration | Engle-Granger Cointegration, Ornstein-Uhlenbeck Half-Life & Hurst Exponent Pairs Scanner |
| **05** | `v5.0` Sectors & Book Risk | 12-ETF Sector Rotation Treemap + Live Alpaca Book VaR / Expected Shortfall & Stress Scenarios |
| **06** | `v3.0` Walk-Forward & IC | Purged Walk-Forward Validation & Rolling Information Coefficient (IC) Decay |
| **07** | `v3.0` Ledoit-Wolf Optimizer | Shrinkage Covariance Beta-Neutral Portfolio Optimizer |
| **08** | `v2–v3` C++17 American PDE | Crank-Nicolson PSOR American Option PDE Pricer + 7 Greeks (including Vanna & Volga) |
| **09** | `v3–v6` OMS, Watchlists & Alerts | Alpaca Paper Bracket OMS (Hard-Wired to v12 Firewall), Trade Journal, Watchlists, Discord/Slack Alerts & Opt-In Autopilot |
| **10** | `v7.0` Frontier Physics & AI | Marchenko-Pastur RMT + Mantegna MST, 3-State Gaussian HMM, Split Conformal 90%/95% SL/PT, Almgren-Chriss PDE, Breeden-Litzenberger Tail PDF, C++17 Rough Bergomi ($H \approx 0.10$) & PyTorch Deep Hedging CVaR |
| **11** | `v8.0` ML Alpha & CPCV | Fractionally Differentiated Features ($\text{FFD}(d^*)$), Dollar Bars, CUSUM & Shannon Entropy, Triple-Barrier Meta-Labeling + Bet Sizing, CPCV (15 splits) + DSR + PBO, Cross-Sectional 7-Factor OLS Neutralizer |
| **12** | `v9.0` Microstructure & TCA | Live L2 ML-OFI & Stoikov Micro-Price, VPIN & Kyle's Lambda Circuit Breaker, **C++17 Hawkes Process MLE ($\eta = \alpha/\beta$)**, Avellaneda-Stoikov Quoter, Bouchaud Propagator & Live Execution TCA |
| **13** | `v10.0` Derivatives & eSSVI | **C++17 Arbitrage-Free eSSVI Surface**, **C++17 COS Bates SVJ Jump-Diffusion**, Bootstrapped Live FRED Zero/Forward Yield Curve, Rough Path Signatures (Level-2 Lévy Area Lead-Lag) & Carr-Madan Variance Swap VRP / Dispersion |
| **14** | `v11.0` Alt-Data, HRP & Stress | SEC EDGAR Form 4 / 13D / 13G Crowding, Loughran-McDonald Financial NLP, Live Call+Put Unusual Options Activity (UOA), López de Prado **HRP** vs. **Black-Litterman**, and 6-Regime Historical Crisis Stress Replay |
| **15** | `v12.0` Strategy Builder & Firewall | Interactive Multi-Leg C++17 Options Strategy Builder (Presets + Custom Legs), 5-Rule Pre-Trade Risk Firewall, MLOps Drift Monitor (PSI/IC/Brier) & One-Click Printable Research Tearsheet (`/api/v12/tearsheet/{symbol}`) |
| **16** | `v14–v15` Shadow Lake, Macro & PEAD | Persistent SQLite/PostgreSQL Signal Lake, Shadow Mode A/B Leaderboard, Cross-Asset 10%-Vol-Targeted Macro Risk-Parity & Earnings PEAD / IV Crush Screener |
| **17** | `v18.0` 15-Pillar Earnings ML | **15-Pillar T-1 Earnings Intelligence**, **ML Forward-Guidance Projector (Beat & Raise vs Cut)**, **SEC XBRL Supply-Chain Inventory-to-Sales & Backlog Demand**, **Supply-Chain Peer Read-Through**, **6D Priced-In Saturation Gate**, **Live Alpaca Front/Back Term-Structure Event Variance & 25d Skew**, **Leave-One-Print-Out Historical Earnings Backtest**, Positive-EV 1DTE Spread/OTM Paper OMS & 3:30 PM ET Phone Alerts |
| **18** | `v18.0` Kalman Stacking & Forensics | **2D Kinematic Kalman Filter Fair-Value & Velocity**, **Purged Out-of-Fold Stacking Meta-Ensemble (Ridge + RF + GBDT)** with **1D/5D/21D/63D Conformal Trajectory Fan**, **SEC XBRL Piotroski F-Score (0–9) + Altman Z-Score + Novy-Marx GP/A + ROIC-WACC EVA + Sloan Accrual Screen**, **Dynamic Fractional-Kelly + 95%-CVaR Multi-Pod Allocator**, and Live Feed Provenance Auditor |

---

## C++17 Quantitative Engine (`src_cpp/pricing_engine.cpp` → `quant_math`)
- **Black-Scholes & 7 Greeks** (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`, `Vanna`, `Volga`) + safeguarded Implied Volatility solver
- **Multi-Core GIL-Free `std::thread` Batch Pricer** (`50,000` contracts in `< 40 ms`)
- **Crank-Nicolson PSOR American PDE Pricer** with continuous/discrete dividend yield
- **Heston Little Trap**, **Hagan SABR**, **Rough Bergomi ($H=0.10$)**, **Arbitrage-Free eSSVI**, **Fang-Oosterlee COS Bates SVJ Jump-Diffusion**, **O(N) Recursive Exponential-Kernel Hawkes MLE**, and **Static No-Arbitrage Surface Auditor**

---

## Quick Start (Local or Docker / Render)

```bash
# 1. Configure API keys (copy .env.example -> .env; never commit .env)
cp .env.example .env

# 2. Build the C++17 quant_math extension
python3 setup.py build_ext --inplace

# 3. Run the full verification suite (38 tests across all 19 desks)
PYTHONPATH=. pytest -q tests/

# 4. Launch the 19-desk institutional workstation
uvicorn src_python.api_server:app --host 0.0.0.0 --port 8000
```

> **Cloud Deployment (Render Docker):** `Dockerfile` automatically installs CPU PyTorch, compiles `quant_math`, pins `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` / `TORCH_NUM_THREADS=1` for 512MB RAM stability, and starts Uvicorn on `${PORT:-8000}`. Optionally set `DATABASE_URL` (PostgreSQL) for persistent cloud storage across redeploys.