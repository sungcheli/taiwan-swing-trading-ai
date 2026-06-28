"""
fetcher.py — Data fetching from FinMind API and TWSE OpenAPI.

Two sources:
  - FinMind  : historical prices, institutional flows (free tier, token optional)
  - TWSE API : stock listing/info (free, no auth)

Usage:
  fetcher = StockFetcher(finmind_token="your_token")  # token = faster rate limits
  df = fetcher.fetch_prices("2330", "2023-01-01", "2024-12-31")
"""

import time
import logging
import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

FINMIND_BASE  = "https://api.finmindtrade.com/api/v4/data"
TWSE_BASE     = "https://openapi.twse.com.tw/v1"

# FinMind dataset names we care about
DATASET_PRICES       = "TaiwanStockPrice"
DATASET_INSTITUTIONAL = "TaiwanStockInstitutionalInvestorsBuySell"


class StockFetcher:
    def __init__(self, finmind_token: Optional[str] = None, delay: float = 0.5):
        """
        Args:
            finmind_token : Optional. Free tier works without token but is rate-limited.
                            Get one free at https://finmindtrade.com
            delay         : Seconds to wait between API calls (be polite to free APIs).
        """
        self.token = finmind_token
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "taiwan-swing-trader/1.0"})

    def _finmind_params(self, dataset: str, stock_id: str,
                        start_date: str, end_date: str) -> dict:
        params = {
            "dataset":    dataset,
            "data_id":    stock_id,
            "start_date": start_date,
            "end_date":   end_date,
        }
        if self.token:
            params["token"] = self.token
        return params

    def _get(self, url: str, params: dict, label: str) -> Optional[pd.DataFrame]:
        """HTTP GET with retry logic and friendly error messages."""
        for attempt in range(3):
            try:
                resp = self.session.get(url, params=params, timeout=30)
                resp.raise_for_status()
                data = resp.json()

                # FinMind wraps data in {"status": 200, "data": [...]}
                if isinstance(data, dict):
                    if data.get("status") != 200:
                        logger.warning(f"{label}: API error — {data.get('msg', 'unknown')}")
                        return None
                    records = data.get("data", [])
                else:
                    records = data  # TWSE returns a plain list

                if not records:
                    logger.debug(f"{label}: no data returned")
                    return None

                return pd.DataFrame(records)

            except requests.exceptions.Timeout:
                logger.warning(f"{label}: timeout (attempt {attempt+1}/3)")
                time.sleep(2 ** attempt)
            except requests.exceptions.RequestException as e:
                logger.error(f"{label}: request failed — {e}")
                return None

        return None

    # ------------------------------------------------------------------ #
    #  Stock prices                                                        #
    # ------------------------------------------------------------------ #

    def fetch_prices(self, stock_id: str,
                     start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        Fetch daily OHLCV for one stock.

        Returns DataFrame with columns:
            stock_id, date, open, high, low, close, volume, change_pct, turnover
        """
        logger.info(f"Fetching prices: {stock_id}  {start_date} → {end_date}")
        params = self._finmind_params(DATASET_PRICES, stock_id, start_date, end_date)
        df = self._get(FINMIND_BASE, params, f"prices/{stock_id}")
        time.sleep(self.delay)

        if df is None or df.empty:
            return None

        # Normalise column names from FinMind's schema
        rename = {
            "stock_id":           "stock_id",
            "date":               "date",
            "open":               "open",
            "max":                "high",
            "min":                "low",
            "close":              "close",
            "Trading_Volume":     "volume",
            "spread":             "change_pct",   # % change
            "Turnover":           "turnover",
        }
        df = df.rename(columns=rename)

        # Keep only columns we want; add any missing as None
        wanted = ["stock_id", "date", "open", "high", "low",
                  "close", "volume", "change_pct", "turnover"]
        for col in wanted:
            if col not in df.columns:
                df[col] = None

        return df[wanted]

    # ------------------------------------------------------------------ #
    #  Institutional flows (三大法人)                                      #
    # ------------------------------------------------------------------ #

    def fetch_institutional(self, stock_id: str,
                            start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        Fetch foreign investor, trust, and dealer buy/sell data.
        Net buying by institutions is one of the strongest swing signals.
        """
        logger.info(f"Fetching institutional: {stock_id}  {start_date} → {end_date}")
        params = self._finmind_params(DATASET_INSTITUTIONAL, stock_id, start_date, end_date)
        df = self._get(FINMIND_BASE, params, f"institutional/{stock_id}")
        time.sleep(self.delay)

        if df is None or df.empty:
            return None

        # FinMind returns one row per (stock_id, date, name) where name is the investor type
        # Pivot so each date becomes one row with foreign/trust/dealer columns
        try:
            df = df.pivot_table(
                index=["stock_id", "date"],
                columns="name",
                values=["buy", "sell"],
                aggfunc="sum"
            ).reset_index()

            # Flatten multi-index columns
            df.columns = ["_".join(c).strip("_") for c in df.columns]

            # Map to our clean schema
            col_map = {
                "buy_外資及陸資(不含外資自營商)": "foreign_buy",
                "sell_外資及陸資(不含外資自營商)": "foreign_sell",
                "buy_投信":  "trust_buy",
                "sell_投信": "trust_sell",
                "buy_自營商": "dealer_buy",
                "sell_自營商": "dealer_sell",
            }
            df = df.rename(columns=col_map)
            df["stock_id"] = df.get("stock_id_", df.get("stock_id", stock_id))
            df["date"]     = df.get("date_",     df.get("date"))

            for col in ["foreign_buy","foreign_sell","trust_buy",
                        "trust_sell","dealer_buy","dealer_sell"]:
                if col not in df.columns:
                    df[col] = 0

            df["foreign_net"] = df["foreign_buy"] - df["foreign_sell"]
            df["trust_net"]   = df["trust_buy"]   - df["trust_sell"]
            df["dealer_net"]  = df["dealer_buy"]  - df["dealer_sell"]
            df["total_net"]   = df["foreign_net"] + df["trust_net"] + df["dealer_net"]

            wanted = ["stock_id","date",
                      "foreign_buy","foreign_sell","foreign_net",
                      "trust_buy","trust_sell","trust_net",
                      "dealer_buy","dealer_sell","dealer_net","total_net"]
            return df[[c for c in wanted if c in df.columns]]

        except Exception as e:
            logger.error(f"institutional pivot failed for {stock_id}: {e}")
            return None

    # ------------------------------------------------------------------ #
    #  Stock listing (TWSE OpenAPI — free, no token)                      #
    # ------------------------------------------------------------------ #

    def fetch_stock_list(self, market: str = "twse") -> Optional[pd.DataFrame]:
        """
        Fetch all listed stocks from TWSE or TPEx.
        Args:
            market: 'twse' (listed) or 'tpex' (OTC)
        """
        endpoint = {
            "twse": f"{TWSE_BASE}/exchangeReport/STOCK_DAY_ALL",
            "tpex": f"{TWSE_BASE}/exchangeReport/FMTQIK",
        }.get(market)

        if not endpoint:
            logger.error(f"Unknown market: {market}")
            return None

        # Use FinMind's stock info endpoint instead — more reliable
        logger.info(f"Fetching stock list from FinMind ({market})")
        params = {"dataset": "TaiwanStockInfo"}
        if self.token:
            params["token"] = self.token

        df = self._get(FINMIND_BASE, params, "stock_list")
        if df is None:
            return None

        if "type" in df.columns:
            df = df[df["type"] == market].copy()

        rename = {
            "stock_id":          "stock_id",
            "stock_name":        "name",
            "industry_category": "industry_category",
            "type":              "market_type",
            "date":              "listed_date",
        }
        df = df.rename(columns=rename)
        wanted = ["stock_id","name","industry_category","market_type","listed_date"]
        return df[[c for c in wanted if c in df.columns]]
