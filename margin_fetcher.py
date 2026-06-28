"""
margin_fetcher.py — 從 FinMind 抓取融資融券資料並存入資料庫
"""

import sqlite3
import requests
import pandas as pd
import time
import logging
from pathlib import Path
from config import FINMIND_TOKEN

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DB_PATH = Path("data/taiwan_stocks.db")


def init_margin_table(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS margin_trading (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            stock_id        TEXT NOT NULL,
            date            TEXT NOT NULL,
            margin_buy      REAL DEFAULT 0,
            margin_sell     REAL DEFAULT 0,
            margin_balance  REAL DEFAULT 0,
            short_buy       REAL DEFAULT 0,
            short_sell      REAL DEFAULT 0,
            short_balance   REAL DEFAULT 0,
            UNIQUE(stock_id, date)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_margin_stock ON margin_trading(stock_id)")
    conn.commit()
    logger.info("margin_trading 表已建立")


def fetch_margin(stock_id: str, start_date: str = "2014-01-01") -> pd.DataFrame:
    url = "https://api.finmindtrade.com/api/v4/data"
    params = {
        "dataset":    "TaiwanStockMarginPurchaseShortSale",
        "data_id":    stock_id,
        "start_date": start_date,
        "token":      FINMIND_TOKEN,
    }
    try:
        r = requests.get(url, params=params, timeout=30)
        data = r.json()
        if data.get("status") != 200 or not data.get("data"):
            return pd.DataFrame()
        return pd.DataFrame(data["data"])
    except Exception as e:
        logger.warning(f"{stock_id}: 融資融券抓取失敗 — {e}")
        return pd.DataFrame()


def save_margin(conn, stock_id: str, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    df = df.copy()
    df['stock_id'] = stock_id

    col_map = {
        'MarginPurchaseBuy':     'margin_buy',
        'MarginPurchaseSell':    'margin_sell',
        'MarginPurchaseBalance': 'margin_balance',
        'ShortSaleBuy':          'short_buy',
        'ShortSaleSell':         'short_sell',
        'ShortSaleBalance':      'short_balance',
    }
    df = df.rename(columns=col_map)

    needed = ['stock_id','date','margin_buy','margin_sell','margin_balance',
              'short_buy','short_sell','short_balance']
    for col in needed:
        if col not in df.columns:
            df[col] = 0

    rows = df[needed].to_dict('records')
    conn.executemany("""
        INSERT OR IGNORE INTO margin_trading
            (stock_id, date, margin_buy, margin_sell, margin_balance,
             short_buy, short_sell, short_balance)
        VALUES
            (:stock_id, :date, :margin_buy, :margin_sell, :margin_balance,
             :short_buy, :short_sell, :short_balance)
    """, rows)
    conn.commit()
    return len(rows)


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    init_margin_table(conn)

    ids = pd.read_sql("""
        SELECT DISTINCT p.stock_id
        FROM stock_prices p
        JOIN stock_info i ON p.stock_id = i.stock_id
        WHERE i.industry_category IN (
            '半導體業','電子工業','電子零組件業',
            '電腦及週邊設備業','通信網路業','光電業',
            '資訊服務業','數位雲端類','數位雲端',
            '其他電子類','其他電子業'
        )
        AND p.stock_id NOT LIKE '00%'
        AND length(p.stock_id) = 4
    """, conn)['stock_id'].tolist()

    logger.info(f"準備抓取 {len(ids)} 支科技股融資融券...")
    total = 0

    for i, sid in enumerate(ids, 1):
        df = fetch_margin(sid)
        saved = save_margin(conn, sid, df)
        total += saved
        if i % 50 == 0:
            logger.info(f"[{i}/{len(ids)}] 已儲存 {total:,} 筆")
        time.sleep(0.6)

    conn.close()
    logger.info(f"融資融券抓取完成：{total:,} 筆")
    print(f"\n✓ 完成！共 {total:,} 筆融資融券資料")