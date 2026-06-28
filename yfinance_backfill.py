"""
yfinance_backfill.py — 用 Yahoo Finance 補抓 2024 年至今的缺失股價資料
"""

import time
import sqlite3
import logging
import yfinance as yf
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DB_PATH   = Path("data/taiwan_stocks.db")
START     = "2024-01-01"
END       = "2026-05-30"
DELAY     = 0.8   # 每次請求間隔秒數


def get_stock_ids(conn) -> list:
    """取得資料庫中所有股票代號（排除 ETF 和指數）"""
    rows = conn.execute("""
        SELECT DISTINCT stock_id FROM stock_info
        WHERE stock_id NOT LIKE '00%'
        AND length(stock_id) = 4
        ORDER BY stock_id
    """).fetchall()
    return [r[0] for r in rows]


def get_latest_date(conn, stock_id: str) -> str:
    row = conn.execute(
        "SELECT MAX(date) FROM stock_prices WHERE stock_id = ?",
        (stock_id,)
    ).fetchone()
    return row[0] if row[0] else None


def fetch_and_save(conn, stock_id: str, start: str, end: str) -> int:
    df = pd.DataFrame()
    for suffix in [".TW", ".TWO"]:
        ticker = f"{stock_id}{suffix}"
        try:
            df = yf.download(ticker, start=start, end=end,
                             progress=False, auto_adjust=True)
            if not df.empty:
                break
        except Exception:
            continue

    if df.empty:
        return 0

    try:
        df = df.reset_index()
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df['stock_id']   = stock_id
        df['date']       = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')
        df['open']       = df['Open']
        df['high']       = df['High']
        df['low']        = df['Low']
        df['close']      = df['Close']
        df['volume']     = df['Volume']
        df['change_pct'] = None
        df['turnover']   = None

        rows = df[['stock_id','date','open','high','low',
                   'close','volume','change_pct','turnover']].to_dict('records')

        conn.executemany("""
            INSERT OR IGNORE INTO stock_prices
                (stock_id, date, open, high, low, close, volume, change_pct, turnover)
            VALUES
                (:stock_id, :date, :open, :high, :low, :close,
                 :volume, :change_pct, :turnover)
        """, rows)
        conn.commit()
        return len(rows)

    except Exception as e:
        logger.warning(f"{stock_id}: 處理失敗 — {e}")
        return 0

    except Exception as e:
        logger.warning(f"{stock_id}: 失敗 — {e}")
        return 0


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    stock_ids = get_stock_ids(conn)
    logger.info(f"準備補抓 {len(stock_ids)} 支個股，期間 {START} → {END}")

    total  = 0
    errors = 0

    for i, sid in enumerate(stock_ids, 1):
        # 只補抓還沒有 2024 年資料的股票
        latest = get_latest_date(conn, sid)
        if latest and latest >= "2024-12-31":
            logger.debug(f"{sid}: 已有資料到 {latest}，跳過")
            continue

        saved = fetch_and_save(conn, sid, START, END)
        total += saved

        if i % 50 == 0:
            logger.info(f"[{i}/{len(stock_ids)}] 已補抓 {total:,} 筆")

        time.sleep(DELAY)

    conn.close()
    logger.info(f"完成！共補抓 {total:,} 筆，{errors} 個錯誤")
    print(f"\n✓ 補抓完成：{total:,} 筆")
    print("  下一步：python features.py")