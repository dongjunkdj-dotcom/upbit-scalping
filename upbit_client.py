"""Upbit public REST API client for fetching KRW-BTC market and candle data."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import pandas as pd
import requests

BASE_URL = "https://api.upbit.com/v1"
SUPPORTED_MINUTE_UNITS = (1, 3, 5, 10, 15, 30, 60, 240)
STABLECOIN_MARKETS = {"KRW-USDT", "KRW-USDC", "KRW-DAI", "KRW-FDUSD", "KRW-TUSD", "KRW-USD1"}


class UpbitAPIError(RuntimeError):
    """Raised when an Upbit API request fails or returns unexpected data."""


class UpbitClient:
    """Lightweight client for Upbit public quotation endpoints."""

    def __init__(self, timeout: float = 8.0) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = f"{BASE_URL}{path}"
        last_exc: Exception | None = None

        for attempt in range(3):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code == 429:
                    time.sleep(0.35 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(0.2 * (attempt + 1))

        raise UpbitAPIError(f"Upbit API request failed ({url}): {last_exc}") from last_exc

    def get_minute_candles(
        self,
        unit: int = 5,
        market: str = "KRW-BTC",
        count: int = 200,
    ) -> pd.DataFrame:
        """Fetch minute candles and return a chronological DataFrame."""
        if unit not in SUPPORTED_MINUTE_UNITS:
            raise ValueError(f"Unsupported minute unit: {unit}. Must be one of {SUPPORTED_MINUTE_UNITS}")

        clamped_count = max(1, min(count, 200))
        raw = self._get(
            f"/candles/minutes/{unit}",
            params={"market": market, "count": clamped_count},
        )
        if not isinstance(raw, list) or not raw:
            raise UpbitAPIError(f"Empty candle response for {market} ({unit}m)")

        raw_cols = [
            "candle_date_time_kst",
            "opening_price",
            "high_price",
            "low_price",
            "trade_price",
            "candle_acc_trade_volume",
            "candle_acc_trade_price",
        ]
        df = pd.DataFrame(raw)[raw_cols].rename(
            columns={
                "candle_date_time_kst": "timestamp",
                "opening_price": "open",
                "high_price": "high",
                "low_price": "low",
                "trade_price": "close",
                "candle_acc_trade_volume": "volume",
                "candle_acc_trade_price": "value",
            }
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        for col in ("open", "high", "low", "close", "volume", "value"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    def get_ticker(self, market: str = "KRW-BTC") -> dict[str, Any]:
        """Fetch current ticker snapshot for a market."""
        raw = self._get("/ticker", params={"markets": market})
        if not isinstance(raw, list) or not raw:
            raise UpbitAPIError(f"Empty ticker response for {market}")
        return raw[0]

    def get_recent_trades(self, market: str = "KRW-BTC", count: int = 200) -> list[dict[str, Any]]:
        """Fetch recent tick trades for whale/flow analysis."""
        clamped = max(1, min(count, 500))
        raw = self._get("/trades/ticks", params={"market": market, "count": clamped})
        if not isinstance(raw, list):
            raise UpbitAPIError(f"Unexpected trades response for {market}")
        return raw

    def get_orderbook_summary(self, market: str = "KRW-BTC") -> dict[str, Any]:
        """Fetch orderbook and compute spread and bid/ask volume imbalance."""
        raw = self._get("/orderbook", params={"markets": market})
        if not isinstance(raw, list) or not raw:
            raise UpbitAPIError(f"Empty orderbook response for {market}")

        book = raw[0]
        units = book.get("orderbook_units", [])
        total_ask = float(book.get("total_ask_size", 0.0))
        total_bid = float(book.get("total_bid_size", 0.0))
        total = total_ask + total_bid

        best_ask = float(units[0]["ask_price"]) if units else 0.0
        best_bid = float(units[0]["bid_price"]) if units else 0.0
        spread_pct = ((best_ask - best_bid) / best_bid * 100.0) if best_bid > 0 else 0.0
        bid_ratio = (total_bid / total * 100.0) if total > 0 else 50.0

        return {
            "best_ask": best_ask,
            "best_bid": best_bid,
            "spread_pct": spread_pct,
            "total_ask_size": total_ask,
            "total_bid_size": total_bid,
            "bid_ratio": bid_ratio,
            "units": units,
        }

    def fetch_scalping_bundle(
        self,
        market: str = "KRW-BTC",
        units: tuple[int, ...] = (1, 3, 5, 15),
        count: int = 200,
    ) -> dict[str, Any]:
        """Fetch ticker, orderbook, and multiple minute timeframes in one call."""
        ticker = self.get_ticker(market=market)
        orderbook = self.get_orderbook_summary(market=market)
        candles: dict[int, pd.DataFrame] = {}

        for idx, unit in enumerate(units):
            if idx > 0:
                time.sleep(0.08)
            candles[unit] = self.get_minute_candles(unit=unit, market=market, count=count)

        return {
            "market": market,
            "ticker": ticker,
            "orderbook": orderbook,
            "candles": candles,
        }

    def get_krw_market_catalog(self) -> list[dict[str, Any]]:
        """Fetch all non-stablecoin KRW markets with Korean/English names and caution flags."""
        raw = self._get("/market/all", params={"isDetails": "true"})
        if not isinstance(raw, list) or not raw:
            raise UpbitAPIError("Empty market list response from Upbit")
        catalog: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            market = str(item.get("market", ""))
            if not market.startswith("KRW-") or market in STABLECOIN_MARKETS:
                continue
            event = item.get("market_event") or {}
            is_caution = bool(event.get("warning")) or item.get("market_warning") == "CAUTION"
            catalog.append(
                {
                    "market": market,
                    "symbol": market.removeprefix("KRW-"),
                    "korean_name": str(item.get("korean_name") or market),
                    "english_name": str(item.get("english_name") or market),
                    "is_caution": is_caution,
                }
            )
        return catalog

    def get_krw_markets(self) -> dict[str, str]:
        """Fetch all KRW market codes mapped to their Korean names."""
        return {item["market"]: item["korean_name"] for item in self.get_krw_market_catalog()}

    def get_tickers_batch(self, markets: list[str]) -> list[dict[str, Any]]:
        """Fetch ticker snapshots for many markets in batches."""
        results: list[dict[str, Any]] = []
        for idx in range(0, len(markets), 100):
            chunk = markets[idx : idx + 100]
            raw = self._get("/ticker", params={"markets": ",".join(chunk)})
            if isinstance(raw, list):
                results.extend(raw)
            if idx + 100 < len(markets):
                time.sleep(0.1)
        return results

    def get_top_krw_markets(self, top_n: int = 12, ensure_btc: bool = True) -> list[dict[str, Any]]:
        """Return top KRW markets sorted by 24h trade value, attaching Korean names and caution flags."""
        catalog = self.get_krw_market_catalog()
        name_map = {item["market"]: item["korean_name"] for item in catalog}
        caution_map = {item["market"]: bool(item.get("is_caution", False)) for item in catalog}
        tickers = [
            t
            for t in self.get_tickers_batch(list(name_map.keys()))
            if t.get("market") not in STABLECOIN_MARKETS
        ]
        tickers.sort(key=lambda t: float(t.get("acc_trade_price_24h", 0.0)), reverse=True)

        selected = tickers[:top_n]
        selected_codes = {t["market"] for t in selected}
        if ensure_btc and "KRW-BTC" not in selected_codes:
            btc_ticker = next((t for t in tickers if t.get("market") == "KRW-BTC"), None)
            if btc_ticker is not None:
                selected = [btc_ticker, *selected[:-1]]

        for item in selected:
            item["korean_name"] = name_map.get(item["market"], item["market"])
            item["is_caution"] = caution_map.get(item["market"], False)
        return selected

    def fetch_single_market_data(
        self,
        market: str,
        korean_name: str | None = None,
        units: tuple[int, ...] = (3, 5, 15),
        count: int = 120,
        is_caution: bool = False,
    ) -> dict[str, Any]:
        """Fetch ticker and minute candles for a single KRW market."""
        ticker = self.get_ticker(market=market)
        candles: dict[int, pd.DataFrame] = {}
        for idx, unit in enumerate(units):
            if idx > 0:
                time.sleep(0.11)
            candles[unit] = self.get_minute_candles(unit=unit, market=market, count=count)

        return {
            "market": market,
            "korean_name": korean_name or market,
            "is_caution": is_caution,
            "ticker": ticker,
            "candles": candles,
        }

    def get_usd_krw_rate(self) -> float | None:
        """Fetch live USD/KRW exchange rate for Kimchi premium calculation."""
        try:
            resp = self.session.get("https://open.er-api.com/v6/latest/USD", timeout=6.0)
            resp.raise_for_status()
            rate = resp.json().get("rates", {}).get("KRW")
            return float(rate) if rate else None
        except Exception:
            return None

    def get_kimchi_premium(self, symbol: str, upbit_krw_price: float, usd_krw_rate: float | None = None) -> dict[str, float] | None:
        """Compare Upbit KRW price with Binance USDT global price to compute Kimchi premium (%)."""
        if upbit_krw_price <= 0:
            return None
        fx = usd_krw_rate or self.get_usd_krw_rate()
        if not fx or fx <= 0:
            return None
        try:
            resp = self.session.get(
                "https://api.binance.com/api/v3/ticker/price",
                params={"symbol": f"{symbol.upper()}USDT"},
                timeout=6.0,
            )
            if resp.status_code != 200:
                return None
            global_usdt = float(resp.json().get("price", 0.0))
            if global_usdt <= 0:
                return None
            global_krw = global_usdt * fx
            premium_pct = ((upbit_krw_price - global_krw) / global_krw) * 100.0
            return {
                "global_usdt": global_usdt,
                "usd_krw": fx,
                "global_krw": global_krw,
                "premium_pct": premium_pct,
            }
        except Exception:
            return None

    def fetch_multi_market_bundle(
        self,
        top_n: int = 12,
        units: tuple[int, ...] = (3, 5, 15),
        count: int = 120,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Scan top KRW markets and fetch minute candles for each within rate limits."""
        top_tickers = self.get_top_krw_markets(top_n=top_n, ensure_btc=True)
        markets_data: dict[str, dict[str, Any]] = {}
        total_steps = len(top_tickers) * len(units)
        step = 0

        for ticker in top_tickers:
            market = ticker["market"]
            candles: dict[int, pd.DataFrame] = {}
            for unit in units:
                step += 1
                if progress_callback is not None:
                    progress_callback(step, total_steps, f"{ticker['korean_name']} ({market}) {unit}분봉")
                time.sleep(0.11)
                candles[unit] = self.get_minute_candles(unit=unit, market=market, count=count)

            markets_data[market] = {
                "market": market,
                "korean_name": ticker.get("korean_name", market),
                "is_caution": bool(ticker.get("is_caution", False)),
                "ticker": ticker,
                "candles": candles,
            }

        return {
            "units": units,
            "markets": markets_data,
        }
