# ArbitrageFree Quantitative Terminal — Complete Operator Manual & Trading Playbook

This playbook explains **everything displayed across the web application**, **how to operate each of the 21 Execution Desks (`★`, `00` → `19`)**, **exact Eastern Time (ET) entry and exit windows**, **pre-trade checklists**, and **hard risk veto rules**.

> **In-App Quick Access:** Click **`? PLAYBOOK`** in the top header bar (or press `?` on your keyboard from any screen) to open the condensed trading checklist directly inside the live terminal.

---

## 1. Top Masthead & Live Telemetry Sub-Tape

When the web application boots, the sticky top bar continuously streams macro and order-book state:
- **`SOFR · 2Y · 10Y · VIX` (Macro Strip):** Pulled live from the Federal Reserve (`FRED`).
  - *What to watch:* If `VIX > 26` or `2Y > 10Y` (inverted curve widening) alongside rising credit spreads, macro liquidity is tightening — cut position sizes by 35–50%.
- **`Search 10,354 US Equities & ETFs (Ctrl K)`:** Instant global search across every SEC-registered US stock and ETF. From any search result you can jump in 1 click into **`ALPHA`** (Desk 01), **`EARNINGS`** (Desk 17), **`0DTE`** (Desk 19), **`META-ML`** (Desk 18), or **`GEX`** (Desk 02).
- **`? PLAYBOOK`:** Opens the built-in entry timing & risk checklist modal.
- **`AUTH: OPEN` / `AUTH: KEY SET` / `AUTH: LOCKED`:** Optional production write-protection status (`ADMIN_API_TOKEN`). Click to enter your admin token in the browser so OMS orders, kill-switches, and webhook alerts are authenticated.
- **`1Hz LIVE STREAM` (`1Hz EQUITIES` + `24/7 L2 BOOK`) Sub-Tape:** Zero-cost `1.0s` (`1 Hz`) fan-out WebSocket stream (`/ws/stream`) combining persistent **Alpaca IEX WebSocket + Finnhub Trades WebSocket + 42-Symbol Batch Snapshots + 24/7 Kraken/Coinbase L2** to flash live stock prices, re-price active OTM option marks/deltas in `< 0.4 ms` via C++17 `quant_math`, update active TradingView candlestick bars, and trigger Position Guardian ratchets/exits within 1 second.

---

## 2. The Daily Institutional Trading Clock (Eastern Time — ET)

| Time Window (ET) | What Happens Automatically / What You Should Do | Primary Desks |
| :--- | :--- | :--- |
| **09:30 – 09:45 ET** | **DO NOT CHASE THE 9:30 OPEN.** Let the 15-minute Opening Range (`ORB`) form while bid-ask spreads normalize. At **09:35 ET** the CIO scheduler logs morning conviction snapshots. At **09:40 ET** both the **Closed-Loop T+1 Earnings Auto-Grader** and the **Automated T+1 Paper/Broker Exit Manager** fire automatically — marking and closing due T-1 earnings plays, expired 0DTE tickets, and ±45% target/stop positions. | **★ Top 5 & Vault**, **Desk 17**, **Desk 01** |
| **09:50 – 11:30 ET** | **Primary Top-5 Best-of-Best Option & Dynamic Breakout Entry Window.** At **09:50 ET** (right after the 15m ORB settles), the **Morning Top-5 OTM Option & Analyst Upgrade Alert** automatically dispatches. Open **`★ Top 5 Best Signals & Vault`** to review the Top 5 cross-validated OTM `CALL`/`PUT` plays, the **Dynamic Market-Wide Breakouts & Analyst Upgrades Radar**, **Live Options Book Greeks & Auto-Roll Advisor**, and live SEC Form 8-K (`Item 2.02`) PEAD catalysts. | **★ Top 5 & Vault**, **Desk 00**, **Desk 01**, **Desk 18** |
| **09:35 – 16:00 ET (Every 1s + 5m Sweep)** | **Real-Time `1 Hz` Intraday Position Guardian & Breakeven Trailing-Stop Ratchet (automatic).** Every second off the live `1 Hz` C++17 option stream (plus a full 5-minute ledger sweep), the Guardian watches open Options OMS tickets & active Signal Vault plays: once an option crosses `+25%` ROI (`PT1`), it arms a `+3%` breakeven profit floor; above `+40%` ROI, it trails at `max(+20%, peak − 18%)`; and auto-exits tickets within 1 second if price retraces through an armed floor, hits `+65%` (`PT2`), or breaches `-42%`. | **★ Top 5 & Vault** |
| **12:00 – 14:30 ET** | **Intraday 0DTE Pin & Credit/Debit Spread Window.** Midday noon CIO scan runs at **12:00 ET**. Evaluate front-expiry Dealer Gamma, Charm shares into 4:00 PM close, and the ATM Straddle Expected-Move Cone for defined-risk 0DTE spreads or Iron Condors. | **Desk 19**, **Desk 02**, **Desk 12** |
| **15:30 – 15:55 ET** | **Pre-Earnings T-1 Entry Window.** At **15:30 ET** the T-1 Earnings Alerter scans tomorrow's releases (AMC today / BMO tomorrow). Enter approved **1DTE Debit Spreads** between **15:35 and 15:55 ET** right before the closing bell so you carry zero daytime theta decay before the print. | **Desk 17** |
| **16:20 ET** | **Self-Learning Evolution Cycle (automatic).** After the close the system re-learns factor weights, option \|Δ\|/DTE per regime, stop-band width and research factors. Use **`Export State Backup`** in **`∞ Self-Learning AI Lab`** anytime to download a SHA-256 / HMAC-signed JSON checkpoint of all learned generations, Signal Vault rows, and OMS ledgers. | **∞ Self-Learning AI Lab** |

---

## 3. Master Playbooks: Exact Checklist Before Entering Any Trade

### Playbook 0 — Top 5 Best-of-Best OTM Option Signals, Dynamic Breakouts, Book Greeks & Signal Vault (**`★ Top 5 Best Signals & Vault`**)
- **What It Scans (Beyond Static Watchlists):** Evaluates **40 high-liquidity equities** (`28 High-Potential Growth & Mid-Cap Disruptors` + `10 Core Leaders`), **32 Emerging Optionable Disruptors** (`OKLO, SMR, VRT, ALAB, CRDO, NBIS, LUNR, JOBY, RDDT, HIMS, CAVA, TOST, ZS, MDB, CRSP...`), **PLUS live market-wide Alpaca Screener Movers/Most-Actives, Polygon Gainers/Losers, and Yahoo Movers** enriched with live **Finnhub Analyst Rating velocity & price-target upside** — automatically injecting newly breaking stocks into the Top-5 competition.
- **Pairwise Correlation De-Clusterer & Drawdown-Adaptive Capital Governor:** Enforces max `2` same-direction picks per theme and pairwise 60-session directional correlation `< 0.72` (reporting `Effective Independent Bets`), while the **Capital Governor** scales contract sizing (`1.00×` Normal → `0.65×` Caution → `0.35×` Defensive → `0.20×` Cooldown) based on rolling realized drawdown and consecutive losing streaks.
- **4-Gate + Empirical Bayes + 3-Agent Adversarial Debate Committee:** Every ranked pick (`#1` through `#5`) must pass:
  1. **Multi-Factor Alpha, Pre-Market Gap & Unusual RVOL** (`Momentum`, `Pullback Timing`, `VRP`, `Volume Z-Score`, `Live News NLP`).
  2. **2D Kalman Velocity & Purged Stacking Quantile Drift** (`Hurst H`, `Annualized Velocity`, and `Q10..Q90` Quantile Distribution).
  3. **SEC XBRL Forensic Accounting Gate** (`Piotroski F-Score / 9` and `Altman Z-Score` distress filter).
  4. **Live Alpaca Options Chain + C++17 Higher-Order Greeks + Signal Vault Empirical Bayes Multiplier (`0.82x–1.24x`)** selecting the exact liquid **OTM `CALL` or `PUT` contract** (`~14–35 DTE`, `~0.36 |Delta|`, exact `$STRIKE`, `YYYY-MM-DD` expiry, 21-char `OCC` symbol, Entry Limit, Breakeven, Option Stop/PT1/PT2, Horizon-Matched Quantile EV ROI %, and paired Vertical Debit Spread alternative).
  5. **3-Agent Pre-Trade Debate Committee:** Read the **Bear Counter-Thesis**, **Hard Invalidation Trigger** (exact spot & option stop exit prices), and **Execution Desk Guidance** (`SINGLE LEG OTM` vs. `DEFINED RISK DEBIT SPREAD` when IV or earnings proximity is elevated) printed inside each Top-5 card before clicking Route.
- **Intraday Position Guardian, Two-Way Alpaca Sync, Book Greeks & Auto-Roll:** Click **`Sync Alpaca Paper Book`** to reconcile live Alpaca Paper equities & OCC options into local Book Greeks (`Delta`, `SPY` BWD, `Gamma`, `Vega`, `Theta`, `Charm`). Open option tickets are automatically watched by the 5-minute **Position Guardian** (`+25%` → `+3%` breakeven floor; `+40%` → trailing profit lock), and deep ITM (`|Δ| >= 0.68`) or `<= 5 DTE` winners can be rolled in 1 click via **`1-Click Roll (+21D)`**.
- **Permanent Signal Vault Attribution & CSV Export:** Every signal across `TOP_5_BEST`, `DYNAMIC_DISCOVERY`, `EQUITY_ALPHA`, `EARNINGS_T1`, `INTRADAY_0DTE`, and `SEC_8K_CATALYST` is permanently stored, plotted on the **Cumulative Signal Vault Option Equity Curve**, scored via Shrinkage-Regularized Empirical Bayes desk/theme multipliers, and exportable in 1 click via **`Export CSV ⬇`**.

---

### Playbook A — Pre-Earnings T-1 Option Trade (**Desk 17: Pre-Earnings T-1 Playbook**)
- **When to Enter:** **1 day before the earnings release (`T-1`) between 3:35 PM and 3:55 PM ET** (for After-Market-Close prints today, enter 3:35–3:55 PM ET today; for Before-Market-Open prints tomorrow, enter 3:35–3:55 PM ET today).
- **When to Exit:** **Next morning (`T+1`) between 9:35 AM and 10:10 AM ET.** Never hold a 1DTE earnings option to expiration afternoon hoping for a miracle reversal.
- **6 Things You MUST Check on Desk 17 Before Clicking Route:**
  1. **Decisive Play Callout Banner:** Must read `BUY 1DTE OTM CALL DEBIT SPREAD`, `BUY 1DTE OTM PUT DEBIT SPREAD`, `SELL 1DTE IRON CONDOR`, or (rarely, when IV is cheap) `BUY 1DTE OTM CALL/PUT`. **If it reads `SKIP / NO TRADE`, DO NOT TRADE IT.** (Our 25-stock season backtest proves skipping low-edge prints is where +16.9% relative alpha comes from.)
  2. **Priced-In Saturation Audit (`< 68 / 100` for Bullish Calls):** Located in the middle-right card. If Priced-In is `>= 72/100` (`PRICED FOR PERFECTION TRAP`), the stock has already rallied hard over the last 15–30 days into rich valuation — even if they beat EPS, institutions frequently sell the news.
  3. **ML Forward-Guidance Projector:** Check `Projected Guidance Call` and `Guidance Raise Prob %`. Stocks gap on *next quarter's guidance*, not last quarter's EPS. Require `>= 58%` Raise Prob (`BEAT AND RAISE PROJECTED`) for bullish spreads, or `<= 40%` (`CAUTIOUS` / `CUT WARNING`) for bearish put spreads.
  4. **Supply-Chain XBRL & Peer Read-Through:** Look for `LEAN CHANNEL TIGHT SUPPLY` + `ACCELERATING BACKLOG DEMAND` and positive `Supply-Chain Peer Read` (suppliers/competitors beating rather than warning of inventory glut).
  5. **Straddle vs. Historical Gap Ratio (`IV Crush Ratio`):** Top-right badge in the callout box.
     - Ratio `> 1.22x` means options are expensive relative to actual historical gaps → **never buy naked OTM singles**; use a **Debit Spread** (or Iron Condor if direction is neutral).
     - Ratio `<= 1.00x` with Negative GEX means event vol is cheap → only case where single-leg OTM gamma has positive mathematical EV.
  6. **Structure & Sizing:** Click **`1-Click Atomic Multi-Leg Spread`** (not Naked OTM) and keep `Max Risk %` at **`0.5% – 1.0%` of capital**. Selling the short outer wing offsets 35–45% overnight IV crush and cuts your breakeven move nearly in half.

---

### Playbook B — Intraday 0DTE / 1DTE Index or Liquid Stock Option Trade (**Desk 19: Intraday 0DTE & Season Proof**)
- **Best Tickers:** `SPY`, `QQQ`, `NVDA`, `AAPL`, `MSFT`, `META`, `TSLA` (tight penny-wide option bid-ask spreads).
- **When to Enter:** **10:15 AM – 2:30 PM ET** (set `Hours to Close` to remaining hours until 4:00 PM ET, e.g., `3.5` at 12:30 PM ET).
- **When to Exit:** Take profit at **+40% to +65% of max credit/debit profit**, or close **by 3:45 PM ET** to avoid 3:50 PM market-on-close pin risk.
- **4 Things You MUST Check on Desk 19:**
  1. **Dealer GEX Regime (`Net GEX $M`):**
     - **`POSITIVE GAMMA MEAN REVERT PIN` (Green bars dominate):** Market-makers buy dips and sell rallies, pinning price toward the **`Pin Magnet`** strike. Favor **`SELL 0DTE IRON CONDOR`** or **Credit Spreads** placed outside the **ATM Straddle Expected-Move Band** and **Put/Call Walls**.
     - **`NEGATIVE GAMMA MOMENTUM CASCADE` (Red bars dominate):** Market-makers hedge *with* the move, accelerating breakouts. Do NOT sell Iron Condors in negative gamma — trade **0DTE Call/Put Debit Spreads** in the direction of the 15m ORB breakout.
  2. **Dealer Charm & Vanna to Close:**
     - `Projected Charm Shares into 4PM > +25,000 shs`: As time decays toward 4:00 PM ET, OTM put delta bleeds off, forcing dealers to mechanically **buy shares** into the close (afternoon bullish tailwind).
     - `Projected Charm Shares < -25,000 shs`: Forces mechanical dealer **selling** into the close.
  3. **Intraday Microstructure Box:** Confirm price vs. `VWAP`, `15m ORB` range, and ensure `VPIN < 0.62` and `Hawkes η < 0.85`.
  4. **Risk Cap:** Risk **`0.25% – 0.50%`** max per 0DTE trade using **`1-Click Route Atomic 0DTE Ticket`**.

---

### Playbook C — Multi-Day Equity / High-Potential Swing Trade (**Desks 00, 01, 18 & 09**)
- **Step 1 — Master Screen (`Desk 00: Executive Signal Command`):**
  - Enter your ticker (or click a leader in the Top Unified Conviction Leaderboard) and click **`Synthesize Ticket`**.
  - Require **`STRONG BUY`** / **`BUY`** (Conviction `>= +25`) or **`STRONG SELL`** (Conviction `<= -25`) AND **`5/6` or `6/6` Safety Gates Green** (VPIN, Hawkes, FRED Macro, Drift PSI, Entropy, CPCV).
- **Step 2 — Horizon & Balance-Sheet Check (`Desk 18: Horizon Forecast & Forensics`):**
  - Check the **Multi-Horizon Conformal Price Trajectory Fan (`1D · 5D · 21D · 63D`)**: confirm the gold `Q50 Stacking Median` slopes cleanly in your trade direction and `Kalman SNR > 1.0` (`Hurst H > 0.52` confirms persistent trend vs. `< 0.46` mean-reverting chop).
  - Check **Piotroski F-Score (`>= 6/9`) & Altman Z-Score (`> 3.0 SAFE FORTRESS ZONE`)** with **zero forensic accounting red flags** (avoids channel-stuffing or distressed balance sheets).
- **Step 3 — High-Potential Universe & Option/Bracket Execution (`Desk 01` → `Desk 09`):**
  - On **Desk 01 (`Equity Alpha & Charting`)**, select **`All High-Potential + Core (40 Stocks)`** or **`High-Potential Growth & Mid-Caps Only (28)`** (or sector subsets like `AI, Semis, Quantum & Nuclear Power` / `Fintech, Cybersecurity & Cloud` / `Space, Defense, Biotech & Growth`).
  - Click any stock card or row to open its TradingView candlestick chart, `Intraday VWAP Strip`, and **`Suggested OTM Option Play`** box (`BUY $STRIKE CALL/PUT · EXP YYYY-MM-DD`), then route either the 1-Click OTM Option order or the Alpaca Paper Equity Bracket order.

---

## 4. Complete Reference Guide to All 21 Desks (`★`, `00` → `19`)

| Desk | Name | What Is Shown on Screen & How to Use It |
| :--- | :--- | :--- |
| **★** | **Top 5 Best Signals & Vault** | **Flagship Signal Selector & Permanent Vault.** Displays the **Top 5 Best-of-Best** setups across 40 High-Potential Growth & Core stocks with exact **OTM `CALL`/`PUT` Strike, Expiry (`YYYY-MM-DD` & DTE), OCC Symbol, Entry Premium, Breakeven, Stop/PT1/PT2, Quantile EV ROI %, Vertical Debit Spread alternative, and 1-Click Option Routing**, plus the **Live SEC 8-K Item 2.02 PEAD Streamer**, **09:40 ET Automated T+1 Exit Ledger**, and **All Stored Signals Vault** table. |
| **00** | **Executive Signal Command** | **Master Dashboard.** Synthesizes 10+ underlying models into one Unified Verdict, Conviction Score (`-100..+100`), Conformal `Entry / SL / PT1 / PT2`, 6-Gate Safety Veto strip, and a Gross-vs-Net friction-realistic equity curve (modeling bid-ask spread, square-root market impact, and SOFR borrow). Use this as your **starting checkpoint** for any stock. |
| **01** | **Equity Alpha & Charting** | **40-Stock High-Potential Growth & Core Screener** (`PLTR, ARM, MRVL, ANET, MU, SMCI, CEG, VST, IONQ, SOFI, HOOD, COIN, AFRM, CRWD, PANW, NET, DDOG, SNOW, SHOP, APP, RKLB, ASTS, AXON, UBER, CELH, VRTX, ISRG, LLY` + Core Leaders), Universe Filter dropdown, inline **OTM Call/Put Strike & Expiry** suggestions, TradingView candlesticks, Ridge ML 5D forecast, 5m VWAP/ORB strip, and live SEC/news feed. |
| **02** | **Options Gamma & Payoff** | Strike-by-strike Dealer Gamma Exposure (`GEX`), Call Wall (upside resistance), Put Wall (downside support), Zero-Gamma Flip level, and a 2D Price × Time Options Strategy Payoff Heatmap. Use it to spot pinned vs. explosive index regimes and place stops/targets around option walls. |
| **03** | **Neural Vol & Chain Scanner** | Physics-Informed Neural Network (`OptionPricingPINN`) volatility surface + Dupire local volatility calibration (`0` static calendar/butterfly arbitrage violations) scanning live option chains for `UNDERPRICED` vs. `OVERPRICED` implied volatility contracts. |
| **04** | **Pairs Stat-Arb Scanner** | Market-neutral relative-value pairs desk. Tests Engle-Granger cointegration (`ADF p < 0.05`), OLS Hedge Ratio `β`, Ornstein-Uhlenbeck mean-reversion Half-Life (days), and Spread Z-Score. **Rule:** Enter long/short pair when `|Z| >= 1.75` with `ADF p < 0.05` and Half-Life `< 20d`; exit at `Z = 0`; hard stop at `|Z| = 3.5`. |
| **05** | **Sector Flow & Book VaR** | 12-ETF US Sector Rotation Treemap (20D/60D relative strength) + Live Portfolio Book Risk (`SPY Beta`, `99% Daily VaR`, `Expected Shortfall / CVaR`, and 6 macro shock scenarios). Check daily to ensure you are trading leading sectors and keeping daily 99% VaR `< 2.5%` of NAV. |
| **06** | **Walk-Forward Alpha Audit** | Strictly purged out-of-sample walk-forward backtester & Information Coefficient (`IC`) decay curve across `1D`, `3D`, `5D`, `10D`, and `20D` horizons. Tells you *how many days* our equity factor signal stays predictive (typically peaks around `5D`). |
| **07** | **Market-Neutral Optimizer** | Ledoit-Wolf shrinkage covariance portfolio constructor (`Market-Neutral β=0`, `Max Sharpe`, or `Min Variance`). Converts alpha scores across core holdings into exact dollar-neutral or long-only hedged portfolio weights. |
| **08** | **American Option Pricer** | Compiled C++17 Crank-Nicolson PSOR American PDE pricer, Heston stochastic volatility pricer, multi-core batch benchmark, and analytical Greeks (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`, `Vanna`, `Volga`). Use to compute exact fair value and early-exercise premium on single-stock American options. |
| **09** | **Execution OMS & Alerts** | Alpaca Paper Account telemetry, Firewall-protected Equity Bracket Order Blotter, Emergency **Daily Kill-Switch**, Custom Watchlists, Discord/Slack Alpha Briefing Dispatcher, Realized Trade Journal, and Opt-In Macro-Gated Autopilot (defaults to safe `Dry-Run`). |
| **10** | **Regime Physics & Hedging** | Marchenko-Pastur Random Matrix Theory (`RMT`) correlation absorption ratio, 3-State Gaussian Hidden Markov Model (`CALM_EXPANSION`, `TRANSITION`, `VOLATILITY_CRISIS`), Split Conformal `90%/95%` guaranteed error bands, Almgren-Chriss optimal execution trajectory, Rough Bergomi (`H=0.10`), Breeden-Litzenberger tail crash PDF, and PyTorch CVaR Deep Hedging. |
| **11** | **Factor ML & Overfit Audit** | López de Prado institutional ML defenses: Fractional Differentiation (`FFD d*`), Triple-Barrier Meta-Labeling (`P(Win)` & bet size), Shannon Entropy predictability, Combinatorial Purged Cross-Validation (`CPCV`, 15 paths), Deflated Sharpe Ratio (`DSR`), Probability of Backtest Overfitting (`PBO`), and a 7-Factor OLS Neutralizer. Require `CPCV Verdict = INSTITUTIONAL_GRADE` (`PBO < 35%`). |
| **12** | **Order-Book Flow & TCA** | Live Level-2 Multi-Level Order-Flow Imbalance (`ML-OFI`), Stoikov Micro-Price lead indicator (in bps), **VPIN Toxicity Circuit Breaker**, **C++17 Hawkes Self-Exciting Branching Ratio (`η = α/β`)**, Kyle's Lambda illiquidity impact, Avellaneda-Stoikov market-making quote ladder, and Execution Transaction Cost Analysis (`TCA` grade `A+` to `C`). |
| **13** | **Vol Surface & Yield Curve** | C++17 arbitrage-free `eSSVI` implied volatility surface vs. C++17 `COS Bates SVJ` jump-diffusion skew, Carr-Madan Variance Swap Variance Risk Premium (`VRP = IV² - RV²`), Index Dispersion implied correlation (`ρ`), live bootstrapped `FRED` Zero/Forward Treasury yield curve, and Rough Path Lévy-Area lead-lag pairs. |
| **14** | **Insider Flow & Crisis Stress** | SEC EDGAR Form 4 insider buying/selling & 13D/13G institutional crowding index (`0–100`), Loughran-McDonald financial filing/news NLP sentiment, live Call+Put Unusual Options Activity (`UOA Vol/OI sweeps`), Hierarchical Risk Parity (`HRP`) vs. Black-Litterman weights, and a 6-Regime Historical Crisis Replay (`2008 GFC`, `2020 COVID`, `2022 Rate Shock`, etc.). |
| **15** | **Spread Builder & Risk Gate** | Interactive Multi-Leg Options Strategy Builder (`Iron Condor`, `Bull Call Spread`, `Long Straddle`, `Long Strangle`, `Iron Butterfly` across custom DTE), MLOps Model Drift Canary (`PSI`, rolling `IC`, `Brier`), interactive 5-Rule Pre-Trade Firewall tester, and 1-click **`Export PDF Tearsheet ↗`** memorandum. |
| **16** | **Macro Parity & Drift Lake** | Shadow Mode A/B Champion-Challenger model leaderboard, Cross-Asset `10%`-Vol-Targeted Macro Risk-Parity sleeve weights (`SPY`, `TLT`, `GLD`, `USO`, `QQQ`), **Post-Earnings Announcement Drift (`PEAD`)** multi-week continuation screener (for trading *after* a massive earnings beat), and persistent SQLite/PostgreSQL Signal Lake snapshots. |
| **17** | **Pre-Earnings T-1 Playbook** | **Flagship Pre-Earnings Engine.** 15-Pillar scorecard, ML Forward-Guidance Projector, SEC XBRL quarterly supply-chain inventory/backlog forensics, Peer Read-Through, 6D Priced-In Saturation detector, Leave-One-Print-Out ticker backtest ledger, live Upcoming Earnings Calendar, **Atomic Multi-Leg Spread OMS**, **Live MTM Options Blotter**, **Closed-Loop T+1 (09:40 ET) Auto-Grader + Empirical Bayes Pillar Multipliers**, and 3:30 PM ET Phone/Webhook Alerter. |
| **18** | **Horizon Forecast & Forensics** | 2D Kinematic Kalman Filter fair-value & drift velocity (`bps/day` & `SNR`), Purged Out-of-Fold Stacking Ensemble (`Ridge + Random Forest + Gradient Boosting`) projecting **1D, 5D, 21D, and 63D Conformal Price Fans (`Q10..Q90`)**, SEC XBRL Forensic Accounting (`Piotroski F-Score 0–9`, `Altman Z-Score`, `ROIC vs. WACC EVA`, `Novy-Marx GP/A`, `Sloan Accruals`), **Dynamic Fractional-Kelly + 95%-CVaR Multi-Pod Allocator**, and Live Feed Provenance Audit (`10/10` APIs). |
| **19** | **Intraday 0DTE & Season Proof** | **Top Half:** Live Alpaca 0DTE/1DTE C++17 **Charm, Vanna, Vomma, Speed & Color** strike-by-strike dealer re-hedging flow into the 4:00 PM ET close, ATM Straddle Expected-Move Cone, Pin Magnet, and 1-Click Atomic 0DTE Spread/Condor Router. **Bottom Half:** **25-Ticker Purged Season-Wide Earnings Portfolio Backtester** proving Disciplined 15-Pillar Spreads + Priced-In Veto vs. Unfiltered Blind 1DTE OTM across ~164 real quarterly events with 3% slippage and C++17 IV crush. |

---

## 4b. How to Read the Self-Learning AI Lab (`∞` tab)

1. **Champion Generation (`v1`, `v2`, …):** the model version currently driving signals. `v1` is the factory prior (the original hand-tuned weights).
2. **Champion vs. Best Challenger (Sharpe / Brier):** out-of-sample results on held-out sessions. A challenger is only promoted if it passes *every* gate shown in the Last Cycle box (enough sessions, higher Sharpe by the margin, Brier not worse, Deflated Sharpe ≥ 0.5). "Champion retained" is the normal, healthy outcome most days.
3. **Learned Factor Weights:** green Δ = the learner trusts that factor more in that regime; red = less. Weights can never move outside 0.5×–1.6× of the prior.
4. **Regime Option Policy:** the `|Δ|`, DTE and structure the Top 5 tab will target in today's market regime (`● now`). `LEARNED` means the data justified moving off the 0.36 |Δ| / 21 DTE default.
5. **Stop-Band Coverage:** should hover near 90%. Below 90% → stops automatically widen (multiplier > 1); above → they tighten.
6. **Execution Cost Penalties:** tickers with wide option spreads or bad fills lose points in the Top 5 ranking — prefer names with no penalty.
7. **Research Factor Library:** new ideas start as `CANDIDATE`, become `SHADOW` after forward validation, and only go `LIVE` (small weight, ≤ 15% total) after three consecutive forward passes. Empty is normal — most ideas fail, which protects you from curve-fitting.
8. **Rollback:** if a promoted generation degrades, the system auto-reverts; you can also click **Reinstate** on any earlier generation (admin token required).

---

## 5. Five Hard Veto Rules — When You MUST Stay Flat

1. **Microstructure Toxicity Veto (`Desk 12` / `Desk 17` / `Desk 19`):** Never enter new positions if **`VPIN >= 0.62`** or **`Hawkes η >= 0.85`**. Order flow is dominated by informed liquidity sweeps and self-exciting cascades.
2. **Macro Crisis Veto (`Desk 01` / `Desk 10`):** When **`3-State HMM = VOLATILITY_CRISIS`** and **`FRED Macro Gate < 0.65x`**, automatically cut gross exposure and avoid naked long-delta bets.
3. **Priced-for-Perfection Earnings Trap (`Desk 17`):** Never buy bullish pre-earnings calls/spreads when **`Priced-In Score >= 72/100`** unless Conviction `>= +34` and Guidance Raise Probability `>= 74%`.
4. **Guidance vs. Tape Conflict (`Desk 17`):** If short-term price momentum is bullish (`> 0`) while ML Forward Guidance projects **`GUIDANCE_CUT_OR_MISS_WARNING`**, the engine triggers `NONE_SKIP` — respect the veto.
5. **Pre-Trade Firewall Rejection (`Desk 09` / `Desk 15`):** Never bypass the `±3.0%` fat-finger price collar, `$100,000` single-order risk cap, `15%` single-name concentration ceiling, or Daily Max-Loss Kill-Switch.
