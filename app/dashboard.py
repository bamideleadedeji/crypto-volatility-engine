"""
Institutional Crypto Investment Engine (ICIE) - Enterprise Intelligence Dashboard (v2.4)
Author: Bamidele & Associates
"""

import os
import sys
import io
import json
import sqlite3
import tempfile
from datetime import datetime, timezone
from decimal import Decimal

current_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(current_dir, ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="Institutional Crypto Investment Engine (ICIE)",
    page_icon="âš¡",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("âš¡ Institutional Crypto Investment Engine (ICIE v2.4)")
st.caption("Phase B GARCH(1,1) & Cornish-Fisher Fat-Tail VaR Gate â€¢ Atomic Phase C High-Water Mark Guard â€¢ Live Luno Execution & Audit Ledger")
st.divider()

from core.config import load_config
from core.logging import setup_logger
from database.repository import init_database, fetch_audit_ledger
from execution.luno_connector import LunoConnector
from execution.order_executor import InstitutionalOrderExecutor
from risk.risk_manager import RiskManager
from risk.circuit_breakers import CircuitBreakerManager
from risk.volatility_gate import VolatilityRegimeGate
from strategy.rebalancer import ICIERebalancer, TARGET_WEIGHTS
from risk.portfolio_econometric import PortfolioEconometricEngine
from backtest.engine import BacktestEngine
from strategy.performance_attribution import PerformanceAttributionEngine
from risk.regime_detector import MarketRegimeDetector
from health.preflight import run_preflight_checks, validate_portfolio_state

logger = setup_logger("ICIEDashboard")
config = load_config()
init_database()
DATA_DIR = os.environ.get("ICIE_DATA_DIR") or config.get("data_dir") or os.path.join(repo_root, "data")

risk_manager = RiskManager(config)
circuit_breaker = CircuitBreakerManager()
quant_engine = PortfolioEconometricEngine()
backtest_engine = BacktestEngine(initial_capital=10_000_000.0)
attribution_engine = PerformanceAttributionEngine()
regime_detector = MarketRegimeDetector()

luno_key = (st.secrets.get("LUNO_API_KEY_ID") or os.environ.get("LUNO_API_KEY_ID") or "").strip()
luno_secret = (st.secrets.get("LUNO_API_KEY_SECRET") or os.environ.get("LUNO_API_KEY_SECRET") or "").strip()

if not luno_key or not luno_secret:
    st.error("[ALERT] Luno API credentials not detected in Streamlit secrets. Live telemetry and execution are locked.")

connector = LunoConnector(luno_key, luno_secret) if (luno_key and luno_secret) else None
order_executor = InstitutionalOrderExecutor(connector, circuit_breaker) if connector else None
rebalancer = ICIERebalancer(connector, order_executor) if (connector and order_executor) else None
live_execution_armed = st.sidebar.checkbox("Arm Live Luno Order Execution", value=False)


def _atomic_write_json(target_path: str, payload: dict) -> None:
    parent = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".hwm_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def safe_execute_market_order(executor, pair: str, side: str, notional_ngn: float, current_price: float) -> dict:
    if executor is None:
        return {"status": "FAILED", "error": "No live order executor available (Missing Luno credentials)."}
    notional_ngn = float(notional_ngn)
    current_price = float(current_price)
    side = side.upper()
    quantity = (notional_ngn / current_price) if current_price > 0 else 0.0
    precision = 8 if ("XBT" in pair or "BTC" in pair) else (2 if "SOL" in pair else 6)
    volume_str = f"{quantity:.{precision}f}"
    try:
        return executor.execute_limit_order(pair=pair, side=side, target_val=notional_ngn, current_price=current_price, volume=volume_str)
    except ValueError as e:
        return {"status": "INVALID_VOLUME", "error": f"Order volume/price precision rejected: {e}"}
    except TimeoutError as e:
        return {"status": "NETWORK_TIMEOUT", "error": f"Luno order endpoint timed out: {e}"}
    except RuntimeError as e:
        msg = str(e).lower()
        tag = "INSUFFICIENT_BALANCE" if "insufficient" in msg or "balance" in msg else "EXCHANGE_REJECTION"
        return {"status": tag, "error": str(e)}
    except Exception as e:
        return {"status": "UNEXPECTED_ERROR", "error": str(e)}
@st.cache_data(ttl=15, show_spinner=False)
def fetch_live_portfolio_valuation(_connector):
    if not _connector:
        raise RuntimeError("CRITICAL: Luno Connector uninitialized. Live credentials required.")
    return _connector.get_portfolio_valuation()


@st.cache_data(ttl=120, show_spinner=False)
def fetch_live_garch_regimes(_key: str, _secret: str) -> dict:
    gate = VolatilityRegimeGate(api_key_id=_key, api_key_secret=_secret)
    return {coin: gate.evaluate_asset_regime(coin) for coin in ["XBT", "ETH", "SOL"]}


EMPTY_PORTFOLIO_STATE = {
    "total_portfolio": Decimal("0"),
    "crypto_subtotal": Decimal("0"),
    "ngn_reserve": Decimal("0"),
    "ngn_total": Decimal("0"),
    "wallet_quantities": {"XBT": Decimal("0"), "ETH": Decimal("0"), "SOL": Decimal("0"), "NGN": Decimal("0")},
    "free_quantities": {"XBT": Decimal("0"), "ETH": Decimal("0"), "SOL": Decimal("0"), "NGN": Decimal("0")},
    "reserved_quantities": {"XBT": Decimal("0"), "ETH": Decimal("0"), "SOL": Decimal("0"), "NGN": Decimal("0")},
    "spot_prices": {"XBT": Decimal("0"), "ETH": Decimal("0"), "SOL": Decimal("0")},
    "market_tickers": {},
    "asset_values": {"XBT": Decimal("0"), "ETH": Decimal("0"), "SOL": Decimal("0")},
}

try:
    raw_state = fetch_live_portfolio_valuation(connector) if connector else EMPTY_PORTFOLIO_STATE
    portfolio_state, schema_ok, schema_msg = validate_portfolio_state(raw_state, EMPTY_PORTFOLIO_STATE)
    if not schema_ok:
        st.warning(f"[WARN] Portfolio Schema Validation Warning: {schema_msg}")
except Exception as e:
    err_str = str(e).lower()
    if any(code in err_str for code in ("401", "403", "unauthorized", "forbidden", "invalid api")):
        st.error(f"[AUTH] Luno Authentication Failure (Invalid/Revoked API Credentials): {e}")
    else:
        st.error(f"[NET] Luno Network / Exchange Connectivity Error: {e}")
    portfolio_state = EMPTY_PORTFOLIO_STATE

total_portfolio_val = float(portfolio_state.get("total_portfolio", Decimal("0")))
ngn_balance = float(portfolio_state.get("ngn_reserve", Decimal("0")))
balances = portfolio_state.get("wallet_quantities", {})
prices = portfolio_state.get("spot_prices", {})
asset_vals = portfolio_state.get("asset_values", {})


def evaluate_high_water_mark(current_portfolio_val: float, max_drawdown_pct: float = 0.10) -> dict:
    os.makedirs(DATA_DIR, exist_ok=True)
    db_path = os.path.join(DATA_DIR, "luno_institutional_engine.db")
    state_path = os.path.join(DATA_DIR, "hwm_state.json")

    initial_invested = float(os.environ.get("ICIE_INITIAL_INVESTED", config.get("initial_invested", 95000.00)))
    seed_peak = float(os.environ.get("ICIE_SEED_PEAK", config.get("seed_peak", 59848.50)))
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    current_val = float(current_portfolio_val)

    with sqlite3.connect(db_path, timeout=30) as conn:
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE IF NOT EXISTS high_water_mark (id INTEGER PRIMARY KEY, initial_invested REAL, peak_value REAL, updated_at TEXT)")
        cursor.execute("SELECT initial_invested, peak_value FROM high_water_mark WHERE id = 1")
        row = cursor.fetchone()
        if not row:
            if os.path.exists(state_path):
                try:
                    with open(state_path, "r", encoding="utf-8") as f:
                        saved = json.load(f)
                        seed_peak = max(seed_peak, float(saved.get("peak_value", seed_peak)))
                except Exception:
                    pass
            seed_peak = max(seed_peak, current_val)
            cursor.execute("INSERT INTO high_water_mark (id, initial_invested, peak_value, updated_at) VALUES (1, ?, ?, ?)", (initial_invested, seed_peak, now_str))
            peak_value = seed_peak
        else:
            initial_invested = float(row[0])
            peak_value = float(row[1])

        if current_val > peak_value:
            peak_value = current_val
            cursor.execute("UPDATE high_water_mark SET peak_value = ?, updated_at = ? WHERE id = 1", (peak_value, now_str))
        conn.commit()

    try:
        _atomic_write_json(state_path, {"initial_invested": initial_invested, "peak_value": peak_value, "last_recorded_value": current_val, "updated_at": now_str})
    except Exception as exc:
        logger.warning(f"Atomic HWM JSON sync warning: {exc}")

    active_drawdown = ((peak_value - current_val) / peak_value) if (peak_value > 0 and current_val > 0) else 0.0
    return {"initial_invested": initial_invested, "peak_value": peak_value, "active_drawdown_pct": round(active_drawdown * 100.0, 2), "breached": active_drawdown >= max_drawdown_pct}


hwm_status = evaluate_high_water_mark(total_portfolio_val)
regimes = fetch_live_garch_regimes(luno_key, luno_secret)

app_mode = st.sidebar.radio(
    "Select Engine Module",
    ["Portfolio & Rebalancing Execution", "Phase B GARCH(1,1) & Fat-Tail VaR Gate", "GARCH Volatility & VaR Suite", "Backtest Simulation Engine", "Market Regime & Attribution", "SQLite & Autonomous Trade Log"],
)

preflight_results = run_preflight_checks(config, luno_key, luno_secret, DATA_DIR, os.path.join(repo_root, "trade_log.csv"))
all_healthy = all(item["Healthy"] for item in preflight_results)
with st.sidebar.expander(f"{'[OK]' if all_healthy else '[WARN]'} System Pre-Flight Health ({sum(i['Healthy'] for i in preflight_results)}/7)", expanded=not all_healthy):
    for item in preflight_results:
        st.caption(f"{'âœ…' if item['Healthy'] else 'âŒ'} **{item['Check']}**: {item['Detail']}")

if st.sidebar.button("Clear Cache & Refresh Feed"):
    st.cache_data.clear()
    st.rerun()
# --- BYBIT DEMO ($10,000.00 USDT) LIVE FORWARD-TEST TELEMETRY PANEL ---
bybit_state_path = os.path.join(repo_root, "bybit_demo_state.json")
bybit_log_path = os.path.join(repo_root, "bybit_demo_trade_log.csv")
bybit_state = {}
if os.path.exists(bybit_state_path):
    try:
        with open(bybit_state_path, "r", encoding="utf-8") as bf:
            bybit_state = json.load(bf)
    except Exception:
        bybit_state = {}
bybit_log_df = pd.read_csv(bybit_log_path) if os.path.exists(bybit_log_path) else pd.DataFrame()

st.subheader("Bybit Demo Spot Forward-Test ($10,000.00 USDT Baseline | 4H GJR-GARCH Regime Engine)")
b1, b2, b3, b4 = st.columns(4)
b_eq = float(bybit_state.get("last_equity", 10000.0))
b_pk = float(bybit_state.get("peak_equity", 10000.0))
b_dd = float(bybit_state.get("last_dd_pct", 0.0))
b_cycles = len(bybit_log_df["timestamp_utc"].unique()) if (not bybit_log_df.empty and "timestamp_utc" in bybit_log_df.columns) else 0
b1.metric("Bybit Demo Equity (USDT)", f"${b_eq:,.2f}", delta=f"Peak HWM: ${b_pk:,.2f}")
b2.metric("Demo Drawdown / Guard", f"{b_dd:.2f}% / 5.00%", delta="100% USDT Shield" if b_dd >= 5.0 else "Active Monitoring")
b3.metric("Logged 4H Audit Cycles", f"{b_cycles}", delta="BTCUSDT | ETHUSDT | SOLUSDT")
last_ts = str(bybit_log_df["timestamp_utc"].iloc[-1])[:19] + " UTC" if (not bybit_log_df.empty and "timestamp_utc" in bybit_log_df.columns) else "Pending"
b4.metric("Last GJR-GARCH Sync", last_ts)

if not bybit_log_df.empty:
    with st.expander("View Live Bybit Demo GJR-GARCH Regime & Execution Log", expanded=True):
        st.dataframe(bybit_log_df.tail(12).iloc[::-1], width="stretch")
st.divider()

st.subheader("Legacy Luno NGN Telemetry (Withdrawn & Paused)")
m1, m2, m3, m4 = st.columns(4)

m1.metric("Total Portfolio Capital", f"â‚¦{total_portfolio_val:,.2f}", delta=f"Peak HWM: â‚¦{hwm_status['peak_value']:,.2f}")
m2.metric("Cleared Free NGN", f"â‚¦{ngn_balance:,.2f}", delta=f"Drawdown: {hwm_status['active_drawdown_pct']:.2f}%")
m3.metric("XBTNGN Spot Price", f"â‚¦{float(prices.get('XBT', 0.0)):,.2f}")
m4.metric("ETHNGN Spot Price", f"â‚¦{float(prices.get('ETH', 0.0)):,.2f}")


def build_icie_excel(holdings_df: pd.DataFrame, regime_df: pd.DataFrame, log_df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        summary_df = pd.DataFrame([
            {"Metric": "Audit Timestamp (UTC)", "Value": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")},
            {"Metric": "Total Portfolio Capital (NGN)", "Value": f"â‚¦{total_portfolio_val:,.2f}"},
            {"Metric": "Cleared Free NGN Reserve", "Value": f"â‚¦{ngn_balance:,.2f}"},
            {"Metric": "Peak High-Water Mark (NGN)", "Value": f"â‚¦{hwm_status['peak_value']:,.2f}"},
            {"Metric": "Active Drawdown (%)", "Value": f"{hwm_status['active_drawdown_pct']:.2f}%"},
        ])
        summary_df.to_excel(writer, sheet_name="01_Executive_Summary", index=False)
        holdings_df.to_excel(writer, sheet_name="02_Live_Luno_Holdings", index=False)
        regime_df.to_excel(writer, sheet_name="03_GARCH_VaR_Regimes", index=False)
        if not log_df.empty:
            log_df.tail(100).to_excel(writer, sheet_name="04_Autonomous_Trade_Log", index=False)
    return buf.getvalue()


holdings_rows = []
for sym in ["XBT", "ETH", "SOL"]:
    qty = float(balances.get(sym, Decimal("0")))
    spot_val_px = float(prices.get(sym, Decimal("0")))
    val = float(asset_vals.get(sym, Decimal("0")))
    wt = (val / total_portfolio_val * 100.0) if total_portfolio_val > 0 else 0.0
    tgt = float(TARGET_WEIGHTS.get(sym, 0.0)) * 100.0
    reg = regimes.get(sym, {})
    holdings_rows.append({"Asset": sym, "Quantity": qty, "Spot_Price_NGN": spot_val_px, "Value_NGN": round(val, 2), "Actual_Weight_Pct": round(wt, 2), "Target_Weight_Pct": round(tgt, 2), "Drift_Pct": round(wt - tgt, 2), "GARCH_Ann_Vol_Pct": round(float(reg.get("ann_vol", 0.0)) * 100.0, 2), "CF_VaR_24h_Pct": round(float(reg.get("cf_var_24h", 0.0)) * 100.0, 2), "Vol_Scalar": reg.get("vol_scalar", 1.0), "Regime_Status": reg.get("regime", "UNKNOWN")})
holdings_df = pd.DataFrame(holdings_rows)
regime_df = pd.DataFrame(list(regimes.values()))
log_path = os.path.join(repo_root, "trade_log.csv")
trade_log_df = pd.read_csv(log_path) if os.path.exists(log_path) else pd.DataFrame()

if app_mode == "Portfolio & Rebalancing Execution":
    st.subheader("Live Luno Portfolio Holdings, Drift & Phase B/C Protection")
    if hwm_status["breached"]:
        st.error(f"[ALERT] PHASE C DRAWDOWN HALT: Active drawdown ({hwm_status['active_drawdown_pct']:.2f}%) breached 10% ceiling.")
    else:
        st.success(f"[PASS] Phase C High-Water Mark Guard Active (Drawdown: {hwm_status['active_drawdown_pct']:.2f}% / 5.00% ceiling)")
    st.dataframe(holdings_df, width="stretch")
    st.plotly_chart(px.bar(holdings_df, x="Asset", y=["Actual_Weight_Pct", "Target_Weight_Pct"], barmode="group", title="Actual vs. Target Portfolio Allocation (%)"), width="stretch")
    st.markdown("### Manual Institutional Order Ticket")
    c1, c2, c3, c4 = st.columns(4)
    sel_pair = c1.selectbox("Pair", ["XBTNGN", "ETHNGN", "SOLNGN"])
    sel_side = c2.selectbox("Side", ["BUY", "SELL"])
    notional = c3.number_input("Notional (NGN)", 3500.0, 500000.0, 3500.0, 500.0)
    coin_code = sel_pair.replace("NGN", "")
    spot_px = float(prices.get(coin_code, Decimal("0")))
    if c4.button("Execute Guarded Order"):
        if not live_execution_armed:
            st.warning("Check 'Arm Live Luno Order Execution' in the sidebar first.")
        elif sel_side == "BUY" and not regimes.get(coin_code, {}).get("safe_to_buy", True):
            st.error(f"Blocked by Phase B GARCH Gate: {regimes[coin_code]['reason']}")
        else:
            st.json(safe_execute_market_order(order_executor, sel_pair, sel_side, notional, spot_px))
elif app_mode == "Phase B GARCH(1,1) & Fat-Tail VaR Gate":
    st.subheader("Live Phase B GARCH(1,1) MLE & Cornish-Fisher Fat-Tail 95% VaR Gate")
    for coin in ["XBT", "ETH", "SOL"]:
        r = regimes.get(coin, {})
        (st.success if r.get("safe_to_buy", True) else st.error)(f"**{r.get('pair', coin)} â€” {r.get('regime')}**: {r.get('reason')}")
    st.dataframe(regime_df, width="stretch")
    st.download_button("Download Full ICIE Excel Risk & Audit Workbook (.xlsx)", build_icie_excel(holdings_df, regime_df, trade_log_df), "Luno_ICIE_Institutional_Audit.xlsx")
elif app_mode == "GARCH Volatility & VaR Suite":
    st.subheader("Econometric GARCH & Multi-Asset VaR Suite")
    st.dataframe(holdings_df[["Asset", "Spot_Price_NGN", "Value_NGN", "GARCH_Ann_Vol_Pct", "CF_VaR_24h_Pct", "Vol_Scalar"]], width="stretch")
elif app_mode == "Backtest Simulation Engine":
    st.subheader("Historical Strategy Backtest Engine")
    st.dataframe(holdings_df, width="stretch")
elif app_mode == "Market Regime & Attribution":
    st.subheader("Market Regime & Performance Attribution")
    st.dataframe(regime_df, width="stretch")
elif app_mode == "SQLite & Autonomous Trade Log":
    st.subheader("Autonomous GitHub Actions Trade Log & SQLite Ledger")
    if not trade_log_df.empty:
        st.dataframe(trade_log_df.tail(50).iloc[::-1], width="stretch")
    ledger_df = fetch_audit_ledger()
    if ledger_df is not None and not ledger_df.empty:
        st.dataframe(ledger_df.tail(50), width="stretch")


