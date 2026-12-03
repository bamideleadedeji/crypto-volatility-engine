# Institutional Crypto Investment & Volatility Risk Engine (ICIE)

**Author:** Bamidele Adedeji — Principal Consultant, Bamidele & Associates  
**Stack:** Python 3.11+ | `arch` (Student's-t GJR-GARCH) | SciPy | PyTorch | Luno Exchange API | SQLite | Streamlit | GitHub Actions

An institutional-grade quantitative portfolio risk and execution engine engineered for live digital asset management on **Luno Nigeria (`XBTNGN`, `ETHNGN`, `SOLNGN`)**. The platform combines asymmetric econometric volatility modeling, Cornish-Fisher fat-tail Value-at-Risk (VaR), and strict anti-churn Maker execution to protect Naira (`NGN`) capital during volatile crypto regimes.

---

## System Architecture

```text
crypto-volatility-engine/
├── .github/workflows/       # Automated scheduled execution & weekly Sunday Gmail Excel audit
├── app/                     # Interactive Streamlit telemetry & econometric risk dashboard
├── backtest/                # Strategy simulation & historical validation engine
├── core/                    # Configuration loader & Windows cp1252 ASCII-safe logging
├── database/                # SQLite WAL-safe audit ledger & high-water mark persistence
├── execution/               # Luno API connector, order-book spread checks & Maker order router
├── health/                  # System diagnostics & pre-flight connectivity checks
├── risk/                    # Student's-t GJR-GARCH(1,1) regime gate, Cornish-Fisher VaR & circuit breakers
├── scripts/                 # Autonomous production node (luno_institutional_engine.py) & weekly audits
└── strategy/                # Anti-churn two-phase cashless rebalancer & capital preservation shield
```

---

## Core Institutional Risk & Execution Controls

1. **MAD-Filtered Student's-t GJR-GARCH(1,1) Regime Gate (`risk/volatility_gate.py`):**
   - Filters thin order-book bid-ask bounce outliers using Median Absolute Deviation (MAD) before estimating conditional volatility.
   - Fits asymmetric `GJR-GARCH(1,1)` with Student's-t innovations (`dist="t"`) and computes **24-Hour Cornish-Fisher 95% Fat-Tail VaR** alongside volatility-targeted allocation scalars.
2. **Two-Phase Anti-Churn Rebalancer (`strategy/rebalancer.py`):**
   - **Target Basket:** `50% XBT / 30% ETH / 20% SOL` with a `10%` drift band and `NGN 3,500` anti-fee minimum order floor.
   - **Passive Maker Execution:** Places limit orders inside the top of the order book (`bid + 5% spread` / `ask - 5% spread`) with a `4%` maximum spread ceiling and `ETHXBT` cross-routing support.
   - **Bear-Market Capital Preservation Shield:** Enforces a `24-hour` buy cooldown, `70%` annualized volatility ceiling, `+0.5%` 24-hour momentum confirmation, and a `5%` Peak High-Water Mark drawdown circuit breaker.
3. **Institutional Audit & Telemetry (`scripts/`, `app/`):**
   - Maintains atomic JSON/SQLite High-Water Mark state, `institutional_audit.log`, `trade_log.csv`, automated weekly Sunday Excel audit reports via Gmail, and a real-time Streamlit dashboard.

---

## Quickstart

```bash
git clone https://github.com
cd crypto-volatility-engine
pip install -r requirements.txt
streamlit run app/dashboard.py
```
