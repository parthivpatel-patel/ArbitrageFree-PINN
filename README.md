# ArbitrageFree Quantitative Terminal — Institutional Research, Derivatives & Execution Workstation

[![Tests](https://img.shields.io/badge/pytest-46%20passing-16C784?style=flat-square)](#quick-start-local-or-docker--render)
[![C++17](https://img.shields.io/badge/C%2B%2B17-pybind11%20quant__math-D4AF37?style=flat-square)](#c17-quantitative-engine-src_cpppricing_enginecpp--quant_math)
[![Desks](https://img.shields.io/badge/Workstation-21%20Live%20Desks-60A5FA?style=flat-square)](#architecture--21-institutional-desks--00--19)
[![Playbook](https://img.shields.io/badge/Manual-Operator%20Playbook-D4AF37?style=flat-square)](OPERATOR_PLAYBOOK.md)

**ArbitrageFree** is a ship-ready, full-stack institutional quantitative pricing, volatility surface, alpha generation, dynamic market-wide breakout discovery, market microstructure, closed-loop earnings intelligence, intraday 0DTE dealer-flow, forensic accounting, and multi-leg execution workstation built with a compiled **C++17 (`pybind11`)** quantitative kernel, **PyTorch Fourier-Feature PINN & Deep Hedging**, **1-Second (`1 Hz`) Multi-Feed Real-Time WebSocket Hub (`Alpaca IEX WS + Finnhub WS + 42-Symbol Batch Snapshots + 24/7 Crypto L2`) with Sub-Millisecond C++17 Live Option Re-Pricing**, live multi-provider market feeds (**Alpaca IEX, Screener Movers & Call+Put Options, FRED, Finnhub 133-Metric/Peers/Analyst Ratings/News/Insider MSPR, Polygon Gainers/Losers, Alpha Vantage Earnings/Fundamentals, SEC EDGAR 10,354 US Symbols + Form 8-K Item 2.02 + US-GAAP XBRL CompanyFacts, 24/7 Kraken/Coinbase L2**), and a bespoke matte-obsidian & champagne-gold **FastAPI + Plotly + TradingView** terminal.

> **Complete Operator Manual & Entry Timing Guide:** See [**`OPERATOR_PLAYBOOK.md`**](OPERATOR_PLAYBOOK.md) (or click **`? PLAYBOOK`** in the top bar of the web app) for step-by-step instructions on every metric, exact Eastern Time entry/exit windows, and pre-trade checklists.

---

## Architecture & 21 Institutional Desks (`★`, `00` → `19`)

| Desk | Unified Desk Name | Domain Module (`src_python.domains`) | Institutional Capability |
| :--- | :--- | :--- | :--- |
| **★** | **Top 5 Best Signals & Vault** | `signal_vault` / `market_discovery` / `live_trading_ops` / `realtime_stream` | **De-Clustered 4-Gate + Empirical Bayes Top 5 Best-of-Best Play-Caller** (max 2/theme, pairwise \|ρ\| < 0.72, **3-Agent Adversarial Debate Committee**, **Drawdown-Adaptive Capital Governor**), exact **OTM `CALL`/`PUT` Strike, Expiry, OCC Symbol, Breakeven, Quantile EV ROI % & 1-Click Routing**, **1-Second (`1 Hz`) Live Spot & C++17 Option Mark Streaming + 1-Second Position Guardian Breakeven Ratchet + Two-Way Alpaca Broker Sync**, **Live Options Book Greeks + 1-Click Auto-Roll & `SPY` Delta-Hedge**, **Signal Vault Cumulative Equity Attribution + CSV Export**, **Live SEC 8-K Item 2.02 PEAD Streamer**, **09:40 ET Auto-Exit**, and **09:50 ET Morning Alert Push** |
| **00** | **Executive Signal Command** | `executive_command` | Unified 21-Desk Conviction Synthesizer + **6-Gate Safety Veto** + Friction-Realistic Event Backtester + 1-Click Firewall OMS Routing |
| **01** | **Equity Alpha & Charting** | `equity_alpha` | **72-Stock High-Potential Growth, Dynamic Emerging & Core Universe** (`28 High-Potential Growth + 32 Emerging Mid/Small-Cap Disruptors + 10 Core + 2 ETFs`) with Theme & Dynamic Discovery Selector, Multi-Factor Alpha, Inline **OTM Call/Put Strike & Expiry Ticket**, Ridge ML, 5m VWAP/ORB, **1 Hz Live-Ticking TradingView Candlesticks** & `Ctrl+K` across **10,354 US Stocks/ETFs** |
| **02** | **Options Gamma & Payoff** | `dealer_gamma` | Dealer Gamma Exposure (GEX), Call/Put Walls, Zero-Gamma Flip Level & 2D Options Payoff Matrix |
| **03** | **Neural Vol & Chain Scanner** | `neural_vol_scanner` | Fourier-Feature Arbitrage-Free PINN + Dupire Local Volatility + Live Options Mispricing Scanner |
| **04** | **Pairs Stat-Arb Scanner** | `pairs_stat_arb` | Engle-Granger Cointegration, Ornstein-Uhlenbeck Half-Life & Hurst Exponent Pairs Scanner |
| **05** | **Sector Flow & Book VaR** | `sector_and_var` | 12-ETF Sector Rotation Treemap + Live Portfolio Book VaR / Expected Shortfall & Stress Scenarios |
| **06** | **Walk-Forward Alpha Audit** | `walkforward_audit` | Purged Walk-Forward Validation & Rolling Information Coefficient (IC) Decay (`1D`–`20D`) |
| **07** | **Market-Neutral Optimizer** | `market_neutral_optimizer` | Ledoit-Wolf Shrinkage Covariance Beta-Neutral Portfolio Optimizer |
| **08** | **American Option Pricer** | `quant_math` (C++17) | Crank-Nicolson PSOR American Option PDE Pricer + 12 Analytical Greeks (`Delta`..`Color`) |
| **09** | **Execution OMS & Alerts** | `equity_oms` | Alpaca Paper Bracket OMS (Hard-Wired to Risk Firewall), Trade Journal, Watchlists, Webhook Alerts & Opt-In Autopilot |
| **10** | **Regime Physics & Hedging** | `regime_physics` / `deep_hedging` | Marchenko-Pastur RMT + Mantegna MST, 3-State Gaussian HMM, Split Conformal 90%/95% SL/PT, Almgren-Chriss PDE, Rough Bergomi ($H=0.10$) & PyTorch Deep Hedging CVaR |
| **11** | **Factor ML & Overfit Audit** | `factor_ml` | Fractionally Differentiated Features ($\text{FFD}(d^*)$), CUSUM & Shannon Entropy, Triple-Barrier Meta-Labeling, CPCV (15 splits) + DSR + PBO & 7-Factor OLS Neutralizer |
| **12** | **Order-Book Flow & TCA** | `microstructure` | Live L2 ML-OFI & Stoikov Micro-Price, VPIN & Kyle's Lambda Circuit Breaker, **C++17 Hawkes Process MLE ($\eta = \alpha/\beta$)**, Avellaneda-Stoikov Quoter & Live Execution TCA |
| **13** | **Vol Surface & Yield Curve** | `volatility_surfaces` | **C++17 Arbitrage-Free eSSVI Surface**, **C++17 COS Bates SVJ Jump-Diffusion**, Bootstrapped Live FRED Zero/Forward Yield Curve, Rough Path Signatures & Index Dispersion |
| **14** | **Insider Flow & Crisis Stress** | `filings_and_stress` | SEC EDGAR Form 4 / 13D / 13G Crowding, Loughran-McDonald NLP, Live Call+Put Unusual Options Activity (UOA), **HRP** vs. **Black-Litterman**, and 6-Regime Crisis Replay |
| **15** | **Spread Builder & Risk Gate** | `risk_firewall` | Interactive Multi-Leg C++17 Options Strategy Builder, 5-Rule Pre-Trade Risk Firewall, Model Drift Monitor (PSI/IC/Brier) & Printable Research Tearsheet (`/api/tearsheet/{symbol}`) |
| **16** | **Macro Parity & Drift Lake** | `signal_lake` / `post_earnings_drift` | Persistent SQLite/PostgreSQL Signal Lake, Shadow Mode A/B Leaderboard, Cross-Asset 10%-Vol-Targeted Macro Risk-Parity & Post-Earnings Announcement Drift (PEAD) Screener |
| **17** | **Pre-Earnings T-1 Playbook** | `earnings_intelligence` / `closed_loop_grader` | **15-Pillar T-1 Earnings ML**, **Forward-Guidance Projector**, **SEC XBRL Supply-Chain/Backlog**, **Peer Read-Through**, **6D Priced-In Veto Gate**, **Closed-Loop T+1 (09:40 ET) Auto-Grader & Empirical Bayes Pillar Recalibration**, **Atomic Multi-Leg Options OMS + Live MTM Blotter**, and 3:30 PM ET Phone Alerts |
| **18** | **Horizon Forecast & Forensics** | `horizon_and_forensics` | **2D Kinematic Kalman Filter Fair-Value & Velocity**, **Purged OOF Stacking Fan (1D/5D/21D/63D)**, **SEC XBRL Piotroski F-Score (0–9) + Altman Z-Score + ROIC-WACC EVA + Sloan Accrual Screen**, **Dynamic Fractional-Kelly + 95%-CVaR Multi-Pod Allocator**, and Live System Provenance Auditor |
| **19** | **Intraday 0DTE & Season Proof** | `intraday_0dte` / `season_backtester` | **C++17 Intraday 0DTE/1DTE Dealer Charm, Vanna, Vomma & Speed Re-Hedging Flows into 4:00 PM ET Close**, **Front ATM Straddle Expected-Move Cone + Pin Magnet + Atomic 0DTE Spread/Condor Router**, and **25-Ticker Purged Season-Wide Earnings Options Portfolio Backtester** |

---

## C++17 Quantitative Engine (`src_cpp/pricing_engine.cpp` → `quant_math`)
- **Black-Scholes & 12 Analytical Greeks** (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`, `Vanna`, `Volga`, `Vomma`, `Charm`, `Speed`, `Color`) + safeguarded Newton-Bisection Implied Volatility solver
- **Multi-Core GIL-Free `std::thread` Batch Pricer** (`50,000` contracts in `< 40 ms`)
- **Crank-Nicolson PSOR American PDE Pricer** with continuous dividend yield & early-exercise boundary
- **Heston Little Trap**, **Hagan SABR**, **Rough Bergomi ($H=0.10$)**, **Arbitrage-Free eSSVI**, **Fang-Oosterlee COS Bates SVJ Jump-Diffusion**, **O(N) Recursive Exponential-Kernel Hawkes MLE**, and **Static No-Arbitrage Surface Auditor**

---

## Production Security, Persistence & Autonomous Schedule
- **Zero-Cost (`$0/mo`) 1-Second (`1 Hz`) Live Market & C++17 Option Streaming Hub (`src_python/realtime_stream_v25.py`):** Combines persistent **Alpaca IEX WebSocket (`wss://stream.data.alpaca.markets/v2/iex`)**, **Finnhub Trades WebSocket (`wss://ws.finnhub.io`)**, **42-Symbol Alpaca Batch Snapshots (`/v2/stocks/snapshots`)**, and **24/7 Coinbase/Kraken L2 depth** to stream `1 Hz` live ticks across `/ws/stream`, re-price all active OTM option contracts in `< 0.4 ms` via C++17 `quant_math`, and trigger Position Guardian breakeven ratchets/stops within **1 second**.
- **Optional `ADMIN_API_TOKEN` Execution Security:** Setting `ADMIN_API_TOKEN` enforces constant-time `hmac.compare_digest` verification (`X-Admin-Token` or `Authorization: Bearer <token>`) across all OMS order, multi-leg option, option auto-roll, auto-exit, guardian, broker-sync, state-snapshot, kill-switch, autopilot, scheduler, webhook-alert, and database write endpoints (with a 1-click `AUTH` key prompt in the top bar). Leaving it unset preserves frictionless local research mode.
- **Dual SQLite / Cloud PostgreSQL + Signed JSON State Backup:** `SIGNAL_VAULT`, `SELF_IMPROVER`, `POSITION_GUARDIAN`, `SIGNAL_LAKE_V14`, and `CLOSED_LOOP_GRADER_V19` automatically bind to PostgreSQL when `DATABASE_URL` is configured, or local SQLite (`data/`) otherwise — plus **1-Click SHA-256 / HMAC-SHA256 Signed JSON State Snapshot Export & Restore** (`/api/state/snapshot/export|restore`) so full learned generations, research factors, Signal Vault history, and OMS ledgers persist even on ephemeral free-tier containers.
- **Market-Hours Autonomous ET Lifespan Scheduler:**
  - `Every 1s (1 Hz Live Stream)` + `Every 5m Sweep (09:35–16:00 ET)`: **Real-Time Intraday Position Guardian & Breakeven Trailing-Stop Ratchet** (arms `+3%` breakeven floor at `+25%` ROI, trails `+20%+` above `+40%` ROI, auto-exits breached floors/targets within 1 second, and dispatches deduplicated exit alerts)
  - `09:35 ET`, `12:00 ET`, `15:45 ET`: Executive conviction scan & forward-IC snapshot grading
  - `09:40 ET`: **Closed-Loop T+1 Earnings Auto-Grader & Automated Options Exit Manager** (fetches post-print open, computes Brier score & realized structure ROI, updates Shrinkage-Bayesian 15-pillar weights, and closes due T-1/0DTE/target option tickets with 1.5% slippage)
  - `09:50 ET`: **Post-Opening-Range Top-5 Best-of-Best OTM Option & Dynamic Breakout Alert Push** (dispatches the Top 5 cross-validated OTM Call/Put plays + live Pre-Market Gap & Analyst Upgrade radar to Discord/Slack once the 15m ORB settles)
  - `15:30 ET`: **T-1 Earnings Mobile/Discord/Slack Play-Callout Dispatcher**
  - `16:20 ET`: **Self-Learning Evolution Cycle** (re-learns factor weights, regime option structure, conformal stop bands, execution-cost penalties and research factors; promotes only gated, out-of-sample winners)

---

## Self-Learning AI Lab (`∞` tab · `src_python/self_improving_engine.py`)
The platform improves itself every weekday after the close — within hard, auditable limits.

| Pillar | What it learns | Where it is applied | Guard-rails |
| :--- | :--- | :--- | :--- |
| **1. Online factor weights** | Hedge (multiplicative-weights) + Ridge cross-sectional IC learner over Momentum / Mean-Reversion / Volatility / Order-Flow per alpha regime | Equity Alpha composite, Top 5 scores, Executive Signal Command edge scales | Shrunk toward the hand-tuned prior; each weight bounded to 0.5×–1.6× prior; sum preserved |
| **2. Regime option policy** | Best \|Δ\| (0.28/0.36/0.42) × DTE (14/21/35) and single-leg vs. debit spread per market regime (Calm / Transition / Crisis), blended with realized Signal Vault outcomes | Top 5 Best Signals contract selection | Default kept unless paired t-stat > 2 with positive EV over ≥ 40 samples |
| **3. Champion vs. Challenger** | Purged, embargoed walk-forward OOS long-short Sharpe, Deflated Sharpe and Brier for 4 challengers | Promotes a new model generation | Needs ≥ 40 OOS sessions, Sharpe margin (relaxed when the drift monitor flags `RETRAIN_REQUIRED`), no Brier degradation, DSR ≥ 0.5; versioned with auto- and 1-click rollback |
| **4. TCA + Adaptive Conformal** | Realized OMS fill slippage + live option bid/ask spreads; ACI `α_t ← α_t + γ(α* − err_t)` targeting 90% coverage | Top 5 score penalty; stop-loss width multiplier | Multiplier bounded 0.8–1.4 |
| **5. Alpha Research Agent** | Seeded evolutionary search over a whitelisted OHLCV feature grammar (JSON expressions, safe interpreter — no `eval`) | Bounded overlay on the alpha composite once a factor reaches `LIVE` | Train t > 3, OOS t ≥ 1.5, \|ρ\| < 0.6 vs existing factors, `CANDIDATE → SHADOW → LIVE → RETIRED`, ≤ 15% total weight |

**Safety constitution:** the learner can never change firewall limits, the kill-switch, VPIN/Hawkes breakers or position caps, and it never rewrites or deploys code. Endpoints: `GET /api/self-improve/status|research|history`, `POST /api/self-improve/run|rollback` (admin-token protected). No model guarantees future returns.

---

## Quick Start (Local or Docker / Render)

```bash
# 1. Configure API keys (copy .env.example -> .env; never commit .env)
cp .env.example .env

# 2. Build the C++17 quant_math extension
python3 setup.py build_ext --inplace

# 3. Run the full verification suite (46 tests across all 21 desks, live ops & 1 Hz stream, 0 warnings)
PYTHONPATH=. pytest -q tests/

# 4. Launch the 21-desk institutional workstation
uvicorn src_python.api_server:app --host 0.0.0.0 --port 8000
```

> **Risk Disclaimer:** Quantitative forecasts, options pricing models, and historical walk-forward backtests are strictly for institutional research and paper-trading evaluation. Earnings releases carry irreducible binary jump risk; no model can guarantee future profits.