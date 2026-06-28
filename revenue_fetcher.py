"""
revenue_fetcher.py — 從 FinMind 抓取月營收資料並存入資料庫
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


def init_revenue_table(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS monthly_revenue (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            stock_id    TEXT NOT NULL,
            date        TEXT NOT NULL,
            revenue     REAL,
            yoy         REAL,
            UNIQUE(stock_id, date)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_rev_stock ON monthly_revenue(stock_id)")
    conn.commit()
    logger.info("monthly_revenue 表已建立")


def fetch_revenue(stock_id: str, start_date: str = "2014-01-01") -> pd.DataFrame:
    url = "https://api.finmindtrade.com/api/v4/data"
    params = {
        "dataset":    "TaiwanStockMonthRevenue",
        "data_id":    stock_id,
        "start_date": start_date,
        "token":      FINMIND_TOKEN,
    }
    try:
        r = requests.get(url, params=params, timeout=30)
        data = r.json()
        if data.get("status") != 200 or not data.get("data"):
            return pd.DataFrame()
        df = pd.DataFrame(data["data"])
        return df
    except Exception as e:
        logger.warning(f"{stock_id}: 月營收抓取失敗 — {e}")
        return pd.DataFrame()


def save_revenue(conn, stock_id: str, df: pd.DataFrame) -> int:
    if df.empty:
        return 0

    # 計算 YoY
    df = df.sort_values('date').reset_index(drop=True)
    df['revenue'] = pd.to_numeric(df.get('revenue', df.get('Revenue', 0)),
                                   errors='coerce')

    # YoY = (本月營收 - 去年同月) / 去年同月
    df['date_dt'] = pd.to_datetime(df['date'])
    df = df.set_index('date_dt')
    df['yoy'] = df['revenue'].pct_change(12)
    df = df.reset_index()
    df['date'] = df['date_dt'].dt.strftime('%Y-%m-%d')
    df['stock_id'] = stock_id

    rows = df[['stock_id','date','revenue','yoy']].dropna().to_dict('records')
    conn.executemany("""
        INSERT OR IGNORE INTO monthly_revenue
            (stock_id, date, revenue, yoy)
        VALUES (:stock_id, :date, :revenue, :yoy)
    """, rows)
    conn.commit()
    return len(rows)


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    init_revenue_table(conn)

    # 取得所有科技股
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

    logger.info(f"準備抓取 {len(ids)} 支科技股月營收...")
    total = 0

    for i, sid in enumerate(ids, 1):
        df = fetch_revenue(sid)
        saved = save_revenue(conn, sid, df)
        total += saved

        if i % 50 == 0:
            logger.info(f"[{i}/{len(ids)}] 已儲存 {total:,} 筆")

        time.sleep(0.6)

    conn.close()
    logger.info(f"月營收抓取完成：{total:,} 筆")
    print(f"\n✓ 完成！共 {total:,} 筆月營收資料")