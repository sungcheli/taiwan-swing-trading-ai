"""
pipeline.py — Orchestrates data collection for the swing trading system.

Responsibilities:
  1. Fetch & store stock metadata (run once, or weekly refresh)
  2. Bulk historical backfill (first run — pulls years of data)
  3. Daily incremental update (run each evening after market close)
  4. Resumability — skips stocks already up to date

Typical usage:
  python pipeline.py --mode backfill --start 2020-01-01
  python pipeline.py --mode daily
"""

import logging
import argparse
import sqlite3
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional

from database import init_database, get_connection, log_run, get_latest_date
from fetcher import StockFetcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/pipeline.log"),
    ]
)
logger = logging.getLogger(__name__)

TODAY = datetime.today().strftime("%Y-%m-%d")


class Pipeline:
    def __init__(self, finmind_token: Optional[str] = None):
        init_database()
        self.fetcher = StockFetcher(finmind_token=finmind_token, delay=0.6)

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _save_prices(self, df: pd.DataFrame) -> int:
        """Upsert price rows — skips duplicates gracefully."""
        if df is None or df.empty:
            return 0
        with get_connection() as conn:
            rows = df.to_dict("records")
            conn.executemany("""
                INSERT OR IGNORE INTO stock_prices
                    (stock_id, date, open, high, low, close, volume, change_pct, turnover)
                VALUES
                    (:stock_id, :date, :open, :high, :low, :close,
                     :volume, :change_pct, :turnover)
            """, rows)
        return len(rows)

    def _save_institutional(self, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        with get_connection() as conn:
            rows = df.to_dict("records")
            conn.executemany("""
                INSERT OR IGNORE INTO institutional
                    (stock_id, date,
                     foreign_buy, foreign_sell, foreign_net,
                     trust_buy, trust_sell, trust_net,
                     dealer_buy, dealer_sell, dealer_net, total_net)
                VALUES
                    (:stock_id, :date,
                     :foreign_buy, :foreign_sell, :foreign_net,
                     :trust_buy, :trust_sell, :trust_net,
                     :dealer_buy, :dealer_sell, :dealer_net, :total_net)
            """, rows)
        return len(rows)

    def _save_stock_info(self, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        with get_connection() as conn:
            rows = df.to_dict("records")
            conn.executemany("""
                INSERT OR REPLACE INTO stock_info
                    (stock_id, name, industry_category, market_type, listed_date)
                VALUES
                    (:stock_id, :name, :industry_category, :market_type, :listed_date)
            """, rows)
        return len(rows)

    def _get_all_stock_ids(self) -> list[str]:
        with get_connection() as conn:
            rows = conn.execute("SELECT stock_id FROM stock_info").fetchall()
        return [r["stock_id"] for r in rows]

    def _start_date_for(self, stock_id: str, fallback: str) -> str:
        """
        For incremental updates: start the day after the last stored date.
        Falls back to the provided date if no data exists yet.
        """
        latest = get_latest_date(stock_id)
        if latest:
            next_day = (datetime.strptime(latest, "%Y-%m-%d") + timedelta(days=1))
            return next_day.strftime("%Y-%m-%d")
        return fallback

    def _start_date_for_inst(self, stock_id: str) -> str:
        """取得法人資料的最新日期，用於增量更新。"""
        with get_connection() as conn:
            row = conn.execute(
                "SELECT MAX(date) FROM institutional WHERE stock_id = ?",
                (stock_id,)
            ).fetchone()
        if row and row[0]:
            next_day = (datetime.strptime(row[0], "%Y-%m-%d")
                        + timedelta(days=1))
            return next_day.strftime("%Y-%m-%d")
        return TODAY

    # ------------------------------------------------------------------ #
    #  Public operations                                                   #
    # ------------------------------------------------------------------ #

    def refresh_stock_list(self):
        """Pull the full stock listing from FinMind and store it."""
        logger.info("=== Refreshing stock list ===")
        total = 0
        for market in ["twse", "tpex"]:
            df = self.fetcher.fetch_stock_list(market)
            saved = self._save_stock_info(df)
            logger.info(f"  {market}: {saved} stocks saved")
            total += saved
        log_run("stock_info", TODAY, TODAY, total)
        logger.info(f"Stock list refreshed — {total} total stocks in DB")

    def backfill(self, start_date: str, end_date: str = TODAY,
                 stock_ids: Optional[list] = None, limit: Optional[int] = None):
        """
        Pull historical data for all (or selected) stocks.
        Safe to re-run — uses INSERT OR IGNORE so no duplicates.

        Args:
            start_date : e.g. "2020-01-01"
            end_date   : defaults to today
            stock_ids  : subset of stocks; defaults to everything in stock_info
            limit      : cap the number of stocks (useful for testing)
        """
        ids = stock_ids or self._get_all_stock_ids()
        if limit:
            ids = ids[:limit]

        total_stocks = len(ids)
        logger.info(f"=== Backfill: {total_stocks} stocks  {start_date} → {end_date} ===")

        price_rows = 0
        inst_rows  = 0

        for i, sid in enumerate(ids, 1):
            logger.info(f"[{i}/{total_stocks}] {sid}")

            # Prices
            df_p = self.fetcher.fetch_prices(sid, start_date, end_date)
            price_rows += self._save_prices(df_p)

            # Institutional flows
            df_i = self.fetcher.fetch_institutional(sid, start_date, end_date)
            inst_rows += self._save_institutional(df_i)

        log_run("backfill_prices",  start_date, end_date, price_rows)
        log_run("backfill_inst",    start_date, end_date, inst_rows)
        logger.info(f"Backfill complete — {price_rows} price rows, {inst_rows} institutional rows")

    def daily_update(self, stock_ids: Optional[list] = None):
        """
        每日增量更新：
          - 股價：用 yfinance（免費、快速）
          - 三大法人：用 FinMind（需要token）
        """
        import yfinance as yf
        import time

        ids = stock_ids or self._get_all_stock_ids()
        logger.info(f"=== 每日更新：{len(ids)} 支股票 ===")

        price_rows = 0
        inst_rows = 0
        today = TODAY
        import datetime as dt
        tomorrow = (dt.datetime.today() + dt.timedelta(days=1)).strftime("%Y-%m-%d")

        # ── 第一步：yfinance 更新股價（快速免費）────────────────────────
        logger.info("【股價更新】使用 yfinance...")
        price_batch = []

        for i, sid in enumerate(ids, 1):
            start = self._start_date_for(sid, today)
            if start > today:
                continue

            for suffix in [".TW", ".TWO"]:
                try:
                    df = yf.download(
                        f"{sid}{suffix}", start=start, end=tomorrow,
                        progress=False, auto_adjust=True
                    )
                    if df.empty:
                        continue

                    df = df.reset_index()
                    df.columns = [c[0] if isinstance(c, tuple) else c
                                  for c in df.columns]
                    df['stock_id'] = sid
                    df['date'] = pd.to_datetime(
                        df['Date']).dt.strftime('%Y-%m-%d')
                    df['open'] = df['Open']
                    df['high'] = df['High']
                    df['low'] = df['Low']
                    df['close'] = df['Close']
                    df['volume'] = df['Volume']
                    df['change_pct'] = None
                    df['turnover'] = None

                    rows = df[['stock_id', 'date', 'open', 'high', 'low',
                               'close', 'volume', 'change_pct',
                               'turnover']].to_dict('records')
                    price_batch.extend(rows)
                    break
                except Exception:
                    continue

            # 每100支存一次
            if len(price_batch) >= 1000:
                price_rows += self._save_prices(pd.DataFrame(price_batch))
                price_batch = []
                logger.info(f"  [{i}/{len(ids)}] 已儲存 {price_rows:,} 筆股價")

            time.sleep(0.3)

        # 存剩餘的
        if price_batch:
            price_rows += self._save_prices(pd.DataFrame(price_batch))

        logger.info(f"股價更新完成：{price_rows:,} 筆")

        # ── 第二步：FinMind 更新三大法人────────────────────────────────
        logger.info("【法人更新】使用 FinMind...")
        for i, sid in enumerate(ids, 1):
            start = self._start_date_for_inst(sid)
            if start > today:
                continue
            df_i = self.fetcher.fetch_institutional(sid, start, today)
            inst_rows += self._save_institutional(df_i)

        log_run("daily_prices", today, today, price_rows)
        log_run("daily_inst", today, today, inst_rows)

        # ── 每月10號後自動更新月營收 ──────────────────────────────────────
        from datetime import datetime
        day = datetime.now().day
        if day >= 10:
            logger.info("【月營收更新】執行中...")
            try:
                import subprocess
                result = subprocess.run(
                    ["python", "revenue_fetcher.py"],
                    capture_output=True, text=True
                )
                logger.info("月營收更新完成")
            except Exception as e:
                logger.warning(f"月營收更新失敗：{e}")

        # ── 每週一自動更新融資融券 ────────────────────────────────────────
        weekday = datetime.now().weekday()  # 0=週一
        if weekday == 0:
            logger.info("【融資融券更新】執行中...")
            try:
                import subprocess
                result = subprocess.run(
                    ["python", "margin_fetcher.py"],
                    capture_output=True, text=True
                )
                logger.info("融資融券更新完成")
            except Exception as e:
                logger.warning(f"融資融券更新失敗：{e}")

        logger.info(
            f"每日更新完成 — {price_rows:,} 股價筆數，"
            f"{inst_rows:,} 法人筆數"
        )

    def summary(self):
        """Print a quick health check on what's in the database."""
        with get_connection() as conn:
            n_stocks   = conn.execute("SELECT COUNT(*) FROM stock_info").fetchone()[0]
            n_prices   = conn.execute("SELECT COUNT(*) FROM stock_prices").fetchone()[0]
            n_inst     = conn.execute("SELECT COUNT(*) FROM institutional").fetchone()[0]
            date_range = conn.execute(
                "SELECT MIN(date), MAX(date) FROM stock_prices"
            ).fetchone()
            last_run   = conn.execute(
                "SELECT run_at, data_type, rows_saved FROM pipeline_log ORDER BY id DESC LIMIT 1"
            ).fetchone()

        print("\n── Database summary ──────────────────────")
        print(f"  Stocks tracked   : {n_stocks:,}")
        print(f"  Price rows       : {n_prices:,}")
        print(f"  Institutional    : {n_inst:,}")
        if date_range[0]:
            print(f"  Date range       : {date_range[0]} → {date_range[1]}")
        if last_run:
            print(f"  Last pipeline run: {last_run[0]}  ({last_run[1]}, {last_run[2]} rows)")
        print("──────────────────────────────────────────\n")


# ------------------------------------------------------------------ #
#  CLI entrypoint                                                     #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Taiwan swing trader data pipeline")
    parser.add_argument("--mode", choices=["init", "backfill", "daily", "summary"],
                        default="summary", help="Operation to run")
    parser.add_argument("--start",  default="2020-01-01", help="Backfill start date (YYYY-MM-DD)")
    parser.add_argument("--end",    default=TODAY,        help="Backfill end date (YYYY-MM-DD)")
    parser.add_argument("--stocks", nargs="*",            help="Specific stock IDs (e.g. 2330 2317)")
    parser.add_argument("--limit",  type=int,             help="Max stocks to process (for testing)")
    parser.add_argument("--token",  default=None,         help="FinMind API token")
    args = parser.parse_args()

    pipeline = Pipeline(finmind_token=args.token)

    if args.mode == "init":
        pipeline.refresh_stock_list()

    elif args.mode == "backfill":
        if not args.stocks:
            pipeline.refresh_stock_list()   # ensure stock_info is populated first
        pipeline.backfill(args.start, args.end, args.stocks, args.limit)

    elif args.mode == "daily":
        pipeline.daily_update(args.stocks)

    elif args.mode == "summary":
        pipeline.summary()
