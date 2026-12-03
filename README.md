# Institutional Multi-Asset Forex Quantitative Risk & Execution Engine (FQRE v3.4)

**Author:** Bamidele Adedeji — Principal Consultant, Bamidele & Associates  
**Stack:** Python 3.11+ | MetaTrader 5 (MT5) | Pandas / NumPy | Streamlit | Plotly | PowerShell Daemon | GitHub Actions

An automated quantitative trading and risk platform for systematic multi-asset Forex execution on **Exness MetaTrader 5 (`Exness-MT5Trial10`)**, pairing a Wilder dual-regime ensemble with adaptive position sizing, USD correlation limits, macro news filters, and Streamlit telemetry.

---

## System Architecture

```text
forex-quant-risk-engine/
├── .github/workflows/       # CI/CD & cloud telemetry sync workflows
├── analytics/               # Sharpe (sqrt(252)), Profit Factor, Expectancy & symbol attribution
├── config/                  # YAML risk parameters, ADX thresholds & symbol routing
├── execution/               # Config-driven ATR SL/TP order manager, +1.0R BE trailing & weekend close
├── market_data/             # Live MT5 OHLCV loader & cached Forex Factory macro news filter
├── monitoring/              # ASCII-safe telemetry formatting & audit trail helpers
├── risk/                    # High-Water Mark drawdown circuit breaker, USD correlation guard & sizer
├── strategy/                # Closed-bar Wilder ADX/EMA/RSI dual-regime ensemble (Trend + H4 Pullback)
├── dashboard.py             # Dual-mode Streamlit dashboard (Live local MT5 + cloud snapshot)
├── main.py                  # Core execution orchestrator & snapshot publisher
└── analyze_performance.py   # Executive audit report generator
```

---

## Core Institutional Safeguards

1. **Closed-Bar Wilder Dual-Regime Ensemble (`strategy/ensemble.py`):**
   - Evaluates confirmed closed `H1` and `H4` bars across a 6-pair G7 USD core basket (`GBPUSDm`, `USDCHFm`, `USDJPYm`, `AUDUSDm`, `USDCADm`, `EURUSDm`), isolating volatile JPY crosses.
   - Combines Trend Continuation and H4-Aligned EMA20 Pullbacks with pair-specific Wilder `ADX(14)` and `RSI(14)` filters.
2. **Drawdown-Adaptive & Correlation-Aware Risk Engine (`risk/`):**
   - Scales per-trade risk dynamically during equity drawdowns and concentrated USD exposure.
   - Enforces a 4-position cap, 2-slot same-direction USD exposure limit, 2.0% daily loss guard, 8.0% High-Water Mark circuit breaker, and 60-minute high-impact news blackouts.
3. **Config-Driven ATR Execution & Calibrated Trailing (`execution/order_manager.py`):**
   - Places server-side `1.8x ATR(14)` Stop-Loss and `3.6x ATR(14)` Take-Profit (`1:2` R:R), trailing to Break-Even at `+1.0R`, locking `+0.75R` at `+1.5R`, and closing before Friday rollover.
4. **Executive Telemetry & Dual-Mode Dashboard (`dashboard.py`, `analyze_performance.py`):**
   - Publishes live account snapshots and audit logs for real-time Streamlit Cloud monitoring and automated alerts.

---

## Quickstart

```bash
git clone https://github.com
cd forex-quant-risk-engine
pip install -r requirements.txt
streamlit run dashboard.py
```
