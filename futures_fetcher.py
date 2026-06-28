"""
futures_fetcher.py — 從 FinMind 抓取外資台指期淨部位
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


def init_futures_table(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS futures_institutional (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            date            TEXT NOT NULL,
            foreign_long    REAL DEFAULT 0,
            foreign_short   REAL DEFAULT 0,
            foreign_net     REAL DEFAULT 0,
            trust_long      REAL DEFAULT 0,
            trust_short     REAL DEFAULT 0,
            trust_net       REAL DEFAULT 0,
            UNIQUE(date)
        )
    """)
    conn.commit()
    logger.info("futures_institutional 表已建立")


def fetch_futures(start_date: str = "2014-01-01") -> pd.DataFrame:
    """分年抓取避免資料量限制"""
    import datetime
    all_frames = []
    start_year = int(start_date[:4])
    end_year   = datetime.datetime.now().year

    for year in range(start_year, end_year + 1):
        url = "https://api.finmindtrade.com/api/v4/data"
        params = {
            "dataset":    "TaiwanFuturesInstitutionalInvestors",
            "data_id":    "TX",
            "start_date": f"{year}-01-01",
            "end_date":   f"{year}-12-31",
            "token":      FINMIND_TOKEN,
        }
        try:
            r = requests.get(url, params=params, timeout=30)
            data = r.json()
            if data.get("status") == 200 and data.get("data"):
                df_year = pd.DataFrame(data["data"])
                all_frames.append(df_year)
                logger.info(f"  {year}年：{len(df_year)} 筆")
            time.sleep(0.5)
        except Exception as e:
            logger.warning(f"  {year}年抓取失敗：{e}")
            continue

    if not all_frames:
        return pd.DataFrame()
    return pd.concat(all_frames, ignore_index=True)


def save_futures(conn, df: pd.DataFrame) -> int:
    if df.empty:
        return 0

    # 篩選外資和投信
    foreign = df[df['institutional_investors'] == '外資'].copy()
    trust   = df[df['institutional_investors'] == '投信'].copy()

    if foreign.empty:
        return 0

    result = foreign[['date']].copy()

    # 未平倉口數（比當日買賣更能反映真實部位）
    result['foreign_long']  = pd.to_numeric(
        foreign['long_open_interest_balance_volume'], errors='coerce').fillna(0).values
    result['foreign_short'] = pd.to_numeric(
        foreign['short_open_interest_balance_volume'], errors='coerce').fillna(0).values
    result['foreign_net']   = result['foreign_long'] - result['foreign_short']

    if not trust.empty:
        result['trust_long']  = pd.to_numeric(
            trust['long_open_interest_balance_volume'], errors='coerce').fillna(0).values
        result['trust_short'] = pd.to_numeric(
            trust['short_open_interest_balance_volume'], errors='coerce').fillna(0).values
        result['trust_net']   = result['trust_long'] - result['trust_short']
    else:
        result['trust_long'] = result['trust_short'] = result['trust_net'] = 0

    rows = result.to_dict('records')
    conn.executemany("""
        INSERT OR IGNORE INTO futures_institutional
            (date, foreign_long, foreign_short, foreign_net,
             trust_long, trust_short, trust_net)
        VALUES
            (:date, :foreign_long, :foreign_short, :foreign_net,
             :trust_long, :trust_short, :trust_net)
    """, rows)
    conn.commit()
    return len(rows)


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    init_futures_table(conn)

    logger.info("抓取外資台指期淨部位...")
    df = fetch_futures()
    saved = save_futures(conn, df)
    conn.close()

    logger.info(f"期貨法人資料完成：{saved:,} 筆")
    print(f"\n✓ 完成！共 {saved:,} 筆期貨法人資料")