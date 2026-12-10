import os
import sys
import csv
import json
import logging
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
import numpy as np
from arch import arch_model
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from execution.bybit_demo_connector import BybitDemoConnector, SPOT_SPECS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BybitDemoICIE")

TARGET_WEIGHTS = {"BTC": Decimal("0.50"), "ETH": Decimal("0.30"), "SOL": Decimal("0.20")}
MAX_BUY_ANN_VOL = 0.65      # 65% GJR-GARCH annualized vol ceiling
MIN_BUY_24H_RET = 0.005     # +0.5% positive 24h momentum required
MAX_CF_VAR_24H = 0.075      # 7.5% 24h Cornish-Fisher 95% VaR ceiling
HWM_STOP_DD_PCT = 5.0       # 5.0% High-Water Mark stop-loss to USDT
DRIFT_BAND = Decimal("0.08")
MIN_ORDER_USDT = Decimal("10.00")
STATE_FILE = "bybit_demo_state.json"
LOG_CSV = "bybit_demo_trade_log.csv"


def evaluate_gjr_garch_bybit(connector: BybitDemoConnector, symbol: str) -> dict:
    df = connector.get_public_klines(symbol, interval="60", limit=360)
    if df.empty or len(df) < 60:
        return {"safe_to_buy": False, "ann_vol": 9.99, "cf_var_24h": 0.04, "ret_24h": 0.0, "reason": "Insufficient klines"}
    closes = df["close"].astype(float)
    ret_24h = float((closes.iloc[-1] / closes.iloc[-25]) - 1.0) if len(closes) >= 25 else 0.0
    sma_24h = float(closes.tail(24).mean())
    log_rets = np.log(closes / closes.shift(1)).dropna() * 100.0
    med = float(log_rets.median())
    mad = float(np.median(np.abs(log_rets - med))) or 1e-6
    clean_rets = log_rets.clip(lower=med - 6.0 * 1.4826 * mad, upper=med + 6.0 * 1.4826 * mad)

    am = arch_model(clean_rets, vol="Garch", p=1, o=1, q=1, dist="t")
    res = am.fit(disp="off")
    fcast = res.forecast(horizon=24)
    var_24h_pct2 = float(fcast.variance.iloc[-1].sum())
    sigma_24h = np.sqrt(max(var_24h_pct2, 1e-8)) / 100.0
    ann_vol = float(np.sqrt(max(float(fcast.variance.iloc[-1].mean()), 1e-8)) / 100.0 * np.sqrt(24 * 365))

    std_resid = res.std_resid.dropna()
    s = float(std_resid.skew()) if len(std_resid) > 10 else 0.0
    k = float(std_resid.kurt()) if len(std_resid) > 10 else 0.0
    z = norm.ppf(0.95)
    z_cf = z + (1.0 / 6.0) * (z**2 - 1.0) * s + (1.0 / 24.0) * (z**3 - 3.0 * z) * k - (1.0 / 36.0) * (2.0 * z**3 - 5.0 * z) * (s**2)
    cf_var_24h = float(max(0.01, z_cf * sigma_24h))

    safe = (ann_vol <= MAX_BUY_ANN_VOL) and (cf_var_24h <= MAX_CF_VAR_24H) and (ret_24h >= MIN_BUY_24H_RET) and (float(closes.iloc[-1]) >= sma_24h)
    reason = f"AnnVol={ann_vol*100:.1f}%, CF_VaR24h={cf_var_24h*100:.2f}%, Ret24h={ret_24h*100:+.2f}%"
    return {"safe_to_buy": safe, "ann_vol": ann_vol, "cf_var_24h": cf_var_24h, "ret_24h": ret_24h, "reason": reason}


def append_csv(row: list) -> None:
    exists = os.path.exists(LOG_CSV)
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(["timestamp_utc", "symbol", "side", "qty", "price_usdt", "notional_usdt", "total_equity_usdt", "status"])
        w.writerow(row)


def main() -> None:
    key = os.environ.get("BYBIT_DEMO_API_KEY", "").strip()
    sec = os.environ.get("BYBIT_DEMO_API_SECRET", "").strip()
    if not key or not sec:
        logger.error("Missing BYBIT_DEMO_API_KEY or BYBIT_DEMO_API_SECRET in environment.")
        sys.exit(1)

    conn = BybitDemoConnector(key, sec)
    bals = conn.get_demo_balances()
    tickers = {c: conn.get_spot_ticker(SPOT_SPECS[c]["pair"]) for c in ["BTC", "ETH", "SOL"]}
    vals = {c: bals[c] * tickers[c]["last"] for c in ["BTC", "ETH", "SOL"]}
    total_eq = bals["USDT"] + sum(vals.values())

    state = {"peak_equity": float(total_eq), "positions": {}}
    if os.path.exists(STATE_FILE):
        try:
            loaded = json.load(open(STATE_FILE, encoding="utf-8"))
            state.update(loaded)
        except Exception:
            pass
    if "positions" not in state or not isinstance(state["positions"], dict):
        state["positions"] = {}

    peak = max(float(state.get("peak_equity", 0.0)), float(total_eq))
    dd_pct = ((peak - float(total_eq)) / peak * 100.0) if peak > 0 else 0.0
    state["peak_equity"] = round(peak, 4)
    state["last_equity"] = round(float(total_eq), 4)
    state["last_dd_pct"] = round(dd_pct, 2)

    now_utc = datetime.now(timezone.utc).isoformat()
    logger.info(f"[BYBIT DEMO AUDIT] Equity: ${total_eq:,.2f} USDT | Free USDT: ${bals['USDT']:,.2f} | Peak: ${peak:,.2f} | DD: {dd_pct:.2f}%")

    # 1. Hard 5% Portfolio HWM Stop-Loss to USDT
    if dd_pct >= HWM_STOP_DD_PCT:
        logger.warning(f"[HWM STOP-LOSS] Drawdown {dd_pct:.2f}% >= {HWM_STOP_DD_PCT}%. Liquidating spot holdings to USDT.")
        for c in ["BTC", "ETH", "SOL"]:
            spec = SPOT_SPECS[c]
            qty = bals[c].quantize(spec["qty_step"], rounding=ROUND_DOWN)
            px = tickers[c]["bid"].quantize(spec["px_tick"], rounding=ROUND_DOWN)
            notional = qty * px
            if qty >= spec["min_qty"] and notional >= MIN_ORDER_USDT:
                res = conn.place_spot_limit_order(spec["pair"], "SELL", qty, px)
                append_csv([now_utc, spec["pair"], "SELL_HWM_STOP", str(qty), float(px), float(notional), float(total_eq), f"RET:{res.get('retCode')}"])
            state["positions"].pop(c, None)
        json.dump(state, open(STATE_FILE, "w", encoding="utf-8"), indent=2)
        append_csv([now_utc, "PORTFOLIO", "HOLD_USDT", "0", 0.0, float(total_eq), float(total_eq), f"HWM_SHIELD_ACTIVE ({dd_pct:.2f}% DD)"])
        return

    # 2. Evaluate GJR-GARCH Regime, Dynamic CF-VaR Profit Lock & Rebalance
    for c in ["BTC", "ETH", "SOL"]:
        spec = SPOT_SPECS[c]
        pair = spec["pair"]
        reg = evaluate_gjr_garch_bybit(conn, pair)
        last_px = float(tickers[c]["last"])
        cur_val = vals[c]

        # Dynamic CF-VaR Trailing Profit Lock for active spot positions
        if cur_val >= MIN_ORDER_USDT:
            pos_meta = state["positions"].get(c, {"entry_price": last_px, "peak_price": last_px})
            entry_px = float(pos_meta.get("entry_price", last_px))
            peak_px = max(float(pos_meta.get("peak_price", last_px)), last_px)
            state["positions"][c] = {"entry_price": round(entry_px, 4), "peak_price": round(peak_px, 4)}

            cf_var = reg["cf_var_24h"]
            peak_gain_pct = (peak_px - entry_px) / max(entry_px, 1e-8)
            cur_gain_pct = (last_px - entry_px) / max(entry_px, 1e-8)
            pullback_pct = (peak_px - last_px) / max(peak_px, 1e-8)

            arm_thresh = 0.75 * cf_var
            trail_stop = 0.45 * cf_var
            min_locked_gain = 0.25 * cf_var

            if peak_gain_pct >= arm_thresh and pullback_pct >= trail_stop and cur_gain_pct >= min_locked_gain:
                qty = bals[c].quantize(spec["qty_step"], rounding=ROUND_DOWN)
                px = tickers[c]["bid"].quantize(spec["px_tick"], rounding=ROUND_DOWN)
                notional = qty * px
                if qty >= spec["min_qty"] and notional >= MIN_ORDER_USDT:
                    res = conn.place_spot_limit_order(pair, "SELL", qty, px)
                    logger.info(f"[{pair}] DYNAMIC CF-VAR PROFIT LOCK TRIGGERED: Entry=${entry_px:,.2f}, Peak=${peak_px:,.2f}, Exit=${float(px):,.2f} (+{cur_gain_pct*100:.2f}%)")
                    append_csv([now_utc, pair, "SELL_PROFIT_LOCK", str(qty), float(px), float(notional), float(total_eq), f"LOCKED_+{cur_gain_pct*100:.2f}%_RET:{res.get('retCode')}"])
                    state["positions"].pop(c, None)
                    continue
        else:
            state["positions"].pop(c, None)

        target_usd = total_eq * TARGET_WEIGHTS[c]
        diff_usd = target_usd - cur_val
        logger.info(f"[{pair}] Val=${cur_val:,.2f} vs Target=${target_usd:,.2f} | SafeToBuy={reg['safe_to_buy']} | {reg['reason']}")

        if diff_usd > (total_eq * DRIFT_BAND) and diff_usd >= MIN_ORDER_USDT:
            if not reg["safe_to_buy"]:
                append_csv([now_utc, pair, "HOLD_USDT", "0", last_px, float(total_eq), float(total_eq), f"GARCH_HOLD: {reg['reason']}"])
                continue
            spend = min(diff_usd, bals["USDT"] * Decimal("0.98"))
            px = tickers[c]["ask"].quantize(spec["px_tick"], rounding=ROUND_DOWN)
            qty = (spend / px).quantize(spec["qty_step"], rounding=ROUND_DOWN)
            if qty >= spec["min_qty"] and (qty * px) >= MIN_ORDER_USDT:
                res = conn.place_spot_limit_order(pair, "BUY", qty, px)
                if res.get("retCode") == 0:
                    state["positions"][c] = {"entry_price": float(px), "peak_price": float(px)}
                append_csv([now_utc, pair, "BUY", str(qty), float(px), float(qty * px), float(total_eq), f"RET:{res.get('retCode')}"])
        elif diff_usd < -(total_eq * DRIFT_BAND) and abs(diff_usd) >= MIN_ORDER_USDT:
            px = tickers[c]["bid"].quantize(spec["px_tick"], rounding=ROUND_DOWN)
            qty = min(bals[c], abs(diff_usd) / px).quantize(spec["qty_step"], rounding=ROUND_DOWN)
            if qty >= spec["min_qty"] and (qty * px) >= MIN_ORDER_USDT:
                res = conn.place_spot_limit_order(pair, "SELL", qty, px)
                append_csv([now_utc, pair, "SELL", str(qty), float(px), float(qty * px), float(total_eq), f"RET:{res.get('retCode')}"])

    json.dump(state, open(STATE_FILE, "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()