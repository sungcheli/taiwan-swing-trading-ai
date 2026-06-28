"""
kaggle_importer.py — 將 Kaggle 台股資料集匯入 taiwan_stocks.db

匯入內容：
  1. spdata.csv      → stock_prices 表（1,806支股票，2010~2023）
  2. training_data.csv → fundamentals 表（財報指標）
"""

import sqlite3
import pandas as pd
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DB_PATH = Path("data/taiwan_stocks.db")


def init_fundamentals_table(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS fundamentals (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            stock_id        TEXT NOT NULL,
            publish_date    TEXT NOT NULL,
            season          TEXT,
            roe             REAL,
            gross_margin    REAL,
            op_margin       REAL,
            net_margin      REAL,
            asset_turnover  REAL,
            fin_leverage    REAL,
            qoq             REAL,
            rd_ratio        REAL,
            capex_ratio     REAL,
            inv_turnover    REAL,
            UNIQUE(stock_id, publish_date)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_fund_stock ON fundamentals(stock_id)")
    conn.commit()
    logger.info("fundamentals 表已建立")


def import_prices(conn):
    logger.info("開始匯入股價資料（spdata.csv）...")

    chunk_size = 50000
    total = 0

    for chunk in pd.read_csv('data/spdata.csv', chunksize=chunk_size):
        # 欄位對應
        chunk = chunk.rename(columns={
            '證券代碼': 'stock_id',
            '年月日': 'date',
            '開盤價(元)': 'open',
            '最高價(元)': 'high',
            '最低價(元)': 'low',
            '收盤價(元)': 'close',
            '成交量(千股)': 'volume',
            '成交值(千元)': 'turnover',
        })

        # 日期格式轉換：20100104 → 2010-01-04
        chunk['date'] = pd.to_datetime(
            chunk['date'].astype(str), format='%Y%m%d'
        ).dt.strftime('%Y-%m-%d')

        chunk['stock_id'] = chunk['stock_id'].astype(str).str.strip()
        chunk['volume'] = chunk['volume'] * 1000  # 千股→股
        chunk['turnover'] = chunk['turnover'] * 1000  # 千元→元
        chunk['change_pct'] = None

        rows = chunk[['stock_id', 'date', 'open', 'high', 'low',
                      'close', 'volume', 'change_pct', 'turnover']].to_dict('records')

        conn.executemany("""
            INSERT OR IGNORE INTO stock_prices
                (stock_id, date, open, high, low, close, volume, change_pct, turnover)
            VALUES
                (:stock_id, :date, :open, :high, :low, :close,
                 :volume, :change_pct, :turnover)
        """, rows)
        conn.commit()
        total += len(rows)
        logger.info(f"  已匯入 {total:,} 筆...")

    logger.info(f"股價匯入完成：{total:,} 筆")
    return total


def import_fundamentals(conn):
    logger.info("開始匯入財報資料（training_data.csv）...")

    df = pd.read_csv('data/training_data.csv')
    df = df.rename(columns={
        'Code': 'stock_id',
        'PublishDate': 'publish_date',
        'Season': 'season',
        'ROE': 'roe',
        'GrossMargin': 'gross_margin',
        'OperatingProfitMargin': 'op_margin',
        'NetProfitMargin': 'net_margin',
        'AssetTurnoverRatio': 'asset_turnover',
        'FinancialLeverage': 'fin_leverage',
        'QoQ': 'qoq',
        'R&DExpenseRatio': 'rd_ratio',
        'CapitalExpendituresRatio': 'capex_ratio',
        'InventoryTurnover': 'inv_turnover',
    })

    df['stock_id'] = df['stock_id'].astype(str).str.strip()

    rows = df[['stock_id', 'publish_date', 'season', 'roe', 'gross_margin',
               'op_margin', 'net_margin', 'asset_turnover', 'fin_leverage',
               'qoq', 'rd_ratio', 'capex_ratio', 'inv_turnover']].to_dict('records')

    conn.executemany("""
        INSERT OR IGNORE INTO fundamentals
            (stock_id, publish_date, season, roe, gross_margin,
             op_margin, net_margin, asset_turnover, fin_leverage,
             qoq, rd_ratio, capex_ratio, inv_turnover)
        VALUES
            (:stock_id, :publish_date, :season, :roe, :gross_margin,
             :op_margin, :net_margin, :asset_turnover, :fin_leverage,
             :qoq, :rd_ratio, :capex_ratio, :inv_turnover)
    """, rows)
    conn.commit()

    logger.info(f"財報匯入完成：{len(rows):,} 筆")
    return len(rows)


def update_stock_info(conn):
    """從 spdata.csv 補充 stock_info 表的股票名稱"""
    logger.info("更新股票名稱對照表...")
    df = pd.read_csv('data/spdata.csv', usecols=['證券代碼', '簡稱', 'TSE 產業別'])
    df = df.drop_duplicates('證券代碼')
    df.columns = ['stock_id', 'name', 'industry']
    df['stock_id'] = df['stock_id'].astype(str).str.strip()

    for _, row in df.iterrows():
        conn.execute("""
            INSERT OR IGNORE INTO stock_info (stock_id, name, industry_category)
            VALUES (?, ?, ?)
        """, (row['stock_id'], row['name'], str(row['industry'])))
    conn.commit()
    logger.info(f"股票名稱更新完成：{len(df):,} 支")


def summary(conn):
    print("\n── 匯入後資料庫統計 ─────────────────────")
    for table, col in [('stock_prices', 'stock_id'),
                       ('fundamentals', 'stock_id'),
                       ('stock_info', 'stock_id')]:
        try:
            n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            s = conn.execute(f"SELECT COUNT(DISTINCT {col}) FROM {table}").fetchone()[0]
            print(f"  {table:<20}: {n:>10,} 筆  {s:>6,} 支股票")
        except:
            pass

    dates = conn.execute(
        "SELECT MIN(date), MAX(date) FROM stock_prices").fetchone()
    print(f"  日期範圍：{dates[0]} → {dates[1]}")
    print("─────────────────────────────────────────\n")


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)

    init_fundamentals_table(conn)
    import_prices(conn)
    import_fundamentals(conn)
    update_stock_info(conn)
    summary(conn)

    conn.close()
    print("✓ 所有資料匯入完成！")
    print("  下一步執行：python features.py")