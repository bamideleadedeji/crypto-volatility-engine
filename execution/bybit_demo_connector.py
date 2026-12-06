import os
import json
import urllib.request
from decimal import Decimal
import pandas as pd
from pybit.unified_trading import HTTP

PUBLIC_HOSTS = [
    "https://" + "api.bybitglobal" + ".com",
    "https://" + "api.bybit" + ".com",
]

SPOT_SPECS = {
    "BTC": {"pair": "BTCUSDT", "qty_step": Decimal("0.00001"), "min_qty": Decimal("0.00005"), "px_tick": Decimal("0.01")},
    "ETH": {"pair": "ETHUSDT", "qty_step": Decimal("0.0001"),  "min_qty": Decimal("0.0005"),  "px_tick": Decimal("0.01")},
    "SOL": {"pair": "SOLUSDT", "qty_step": Decimal("0.01"),    "min_qty": Decimal("0.05"),    "px_tick": Decimal("0.01")},
}

class BybitDemoConnector:
    """Bybit V5 Demo Trading Spot API connector (24/7 GitHub Actions + Global Endpoint Resilient)."""

    def __init__(self, api_key: str, api_secret: str):
        self.api_key = api_key.strip().strip('"').strip("'")
        self.api_secret = api_secret.strip().strip('"').strip("'")
        self.session = HTTP(demo=True, api_key=self.api_key, api_secret=self.api_secret, recv_window=15000)
        self.session.client.headers.update({
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36"
        })

    def _fetch_public_json(self, path_and_query: str) -> dict:
        last_err = None
        for host in PUBLIC_HOSTS:
            try:
                url = f"{host}{path_and_query}"
                req = urllib.request.Request(url, headers={
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36"
                })
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"All Bybit public endpoints failed: {last_err}")

    def get_public_klines(self, symbol: str, interval: str = "60", limit: int = 360) -> pd.DataFrame:
        data = self._fetch_public_json(f"/v5/market/kline?category=spot&symbol={symbol}&interval={interval}&limit={limit}")
        rows = data.get("result", {}).get("list", [])
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=["startTime", "open", "high", "low", "close", "volume", "turnover"])
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["timestamp"] = pd.to_datetime(pd.to_numeric(df["startTime"]), unit="ms", utc=True)
        return df.sort_values("timestamp").reset_index(drop=True)

    def get_spot_ticker(self, symbol: str) -> dict:
        data = self._fetch_public_json(f"/v5/market/tickers?category=spot&symbol={symbol}")
        item = (data.get("result", {}).get("list") or [{}])[0]
        bid = Decimal(str(item.get("bid1Price", "0") or "0"))
        ask = Decimal(str(item.get("ask1Price", "0") or "0"))
        last = Decimal(str(item.get("lastPrice", "0") or "0"))
        spread_pct = ((ask - bid) / ask) if ask > 0 else Decimal("0")
        return {"symbol": symbol, "bid": bid, "ask": ask, "last": last, "spread_pct": spread_pct}

    def get_demo_balances(self) -> dict[str, Decimal]:
        try:
            res = self.session.get_wallet_balance(accountType="UNIFIED")
        except Exception:
            self.session.endpoint = "https://" + "api-demo.bybitglobal" + ".com"
            res = self.session.get_wallet_balance(accountType="UNIFIED")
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
        return self.session.place_order(
            category="spot",
            symbol=symbol,
            side="Buy" if side.upper() == "BUY" else "Sell",
            orderType="Limit",
            qty=str(qty),
            price=str(price),
            timeInForce="GTC",
        )
