import os
import hmac
import time
import json
import hashlib
import urllib.request
import urllib.parse
from decimal import Decimal, ROUND_DOWN
import numpy as np
import pandas as pd

BYBIT_DEMO_BASE = "https://" + "api-demo.bybit" + ".com"
BYBIT_MAINNET_PUBLIC = "https://" + "api.bybit" + ".com"

SPOT_SPECS = {
    "BTC": {"pair": "BTCUSDT", "qty_step": Decimal("0.00001"), "min_qty": Decimal("0.00005"), "px_tick": Decimal("0.01")},
    "ETH": {"pair": "ETHUSDT", "qty_step": Decimal("0.0001"),  "min_qty": Decimal("0.0005"),  "px_tick": Decimal("0.01")},
    "SOL": {"pair": "SOLUSDT", "qty_step": Decimal("0.01"),    "min_qty": Decimal("0.05"),    "px_tick": Decimal("0.01")},
}

class BybitDemoConnector:
    """Bybit V5 Demo Trading Spot API connector (https://bybit.com)."""

    def __init__(self, api_key: str, api_secret: str, recv_window: str = "10000"):
        self.api_key = api_key.strip()
        self.api_secret = api_secret.strip()
        self.recv_window = recv_window

    def _signed_request(self, method: str, endpoint: str, params: dict = None) -> dict:
        ts = str(int(time.time() * 1000))
        params = params or {}
        if method == "GET":
            query = urllib.parse.urlencode(sorted(params.items()))
            payload = f"{ts}{self.api_key}{self.recv_window}{query}"
            url = f"{BYBIT_DEMO_BASE}{endpoint}" + (f"?{query}" if query else "")
            body = None
        else:
            query = json.dumps(params, separators=(",", ":"))
            payload = f"{ts}{self.api_key}{self.recv_window}{query}"
            url = f"{BYBIT_DEMO_BASE}{endpoint}"
            body = query.encode("utf-8")

        sig = hmac.new(self.api_secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
        headers = {
            "X-BAPI-API-KEY": self.api_key,
            "X-BAPI-SIGN": sig,
            "X-BAPI-TIMESTAMP": ts,
            "X-BAPI-RECV-WINDOW": self.recv_window,
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ICIE-Quant/3.1",
        }
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_public_klines(self, symbol: str, interval: str = "60", limit: int = 300) -> pd.DataFrame:
        url = f"{BYBIT_MAINNET_PUBLIC}/v5/market/kline?category=spot&symbol={symbol}&interval={interval}&limit={limit}"
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = data.get("result", {}).get("list", [])
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=["startTime", "open", "high", "low", "close", "volume", "turnover"])
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["timestamp"] = pd.to_datetime(pd.to_numeric(df["startTime"]), unit="ms", utc=True)
        return df.sort_values("timestamp").reset_index(drop=True)

    def get_spot_ticker(self, symbol: str) -> dict:
        url = f"{BYBIT_MAINNET_PUBLIC}/v5/market/tickers?category=spot&symbol={symbol}"
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        item = (data.get("result", {}).get("list") or [{}])[0]
        bid = Decimal(str(item.get("bid1Price", "0") or "0"))
        ask = Decimal(str(item.get("ask1Price", "0") or "0"))
        last = Decimal(str(item.get("lastPrice", "0") or "0"))
        spread_pct = ((ask - bid) / ask) if ask > 0 else Decimal("0")
        return {"symbol": symbol, "bid": bid, "ask": ask, "last": last, "spread_pct": spread_pct}

    def get_demo_balances(self) -> dict[str, Decimal]:
        res = self._signed_request("GET", "/v5/account/wallet-balance", {"accountType": "UNIFIED"})
        if res.get("retCode") != 0:
            raise RuntimeError(f"Bybit Demo wallet error: {res.get('retMsg')}")
        coins = (res.get("result", {}).get("list") or [{}])[0].get("coin", [])
        out = {"USDT": Decimal("0"), "BTC": Decimal("0"), "ETH": Decimal("0"), "SOL": Decimal("0")}
        for c in coins:
            sym = c.get("coin", "")
            if sym in out:
                out[sym] = Decimal(str(c.get("walletBalance", "0") or "0"))
        return out

    def place_spot_limit_order(self, symbol: str, side: str, qty: Decimal, price: Decimal) -> dict:
        params = {
            "category": "spot",
            "symbol": symbol,
            "side": "Buy" if side.upper() == "BUY" else "Sell",
            "orderType": "Limit",
            "qty": str(qty),
            "price": str(price),
            "timeInForce": "GTC",
        }
        return self._signed_request("POST", "/v5/order/create", params)


