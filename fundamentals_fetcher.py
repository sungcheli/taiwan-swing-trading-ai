"""
fundamentals_fetcher.py — 從 FinMind 抓取最新財報資料（損益表+資產負債表）
補齊 2024年之後的季報，計算 ROE、毛利率等比率

具備：
  - 方案二：自動跳過已是2026年最新資料的股票，節省API請求
  - 方案三：偵測到IP限流(403)時自動等待後重試，不需手動重跑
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

INCOME_ITEMS = {
    'Revenue': 'revenue',
    'GrossProfit': 'gross_profit',
    'OperatingIncome': 'op_income',
    'IncomeAfterTaxes': 'net_income',
    'OperatingExpenses': 'op_expenses',
}

BALANCE_ITEMS = {
    'TotalAssets': 'total_assets',
    'Liabilities': 'total_liab',
    'Equity': 'total_equity',
    'Inventories': 'inventories',
}


def fetch_statement(dataset: str, stock_id: str, start_date: str = "2023-01-01") -> pd.DataFrame:
    url = "https://api.finmindtrade.com/api/v4/data"
    params = {
        "dataset":    dataset,
        "data_id":    stock_id,
        "start_date": start_date,
        "token":      FINMIND_TOKEN,
    }
    try:
        r = requests.get(url, params=params, timeout=30)
        data = r.json()

        # 方案三：偵測限流，自動等待後重試一次
        if data.get("status") == 403:
            wait = data.get("retry_after", 300)
            logger.warning(f"⚠ 觸發限流（{stock_id} {dataset}），等待 {wait + 5} 秒後重試...")
            time.sleep(wait + 5)
            r = requests.get(url, params=params, timeout=30)
            data = r.json()

        if data.get("status") != 200 or not data.get("data"):
            return pd.DataFrame()
        return pd.DataFrame(data["data"])

    except Exception as e:
        logger.warning(f"{stock_id} {dataset} 抓取失敗：{e}")
        return pd.DataFrame()


def pivot_items(df: pd.DataFrame, item_map: dict) -> pd.DataFrame:
    """把長表格轉成寬表格，只保留需要的會計項目"""
    if df.empty:
        return pd.DataFrame()
    df = df[df['type'].isin(item_map.keys())].copy()
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot_table(index='date', columns='type', values='value', aggfunc='first')
    wide = wide.rename(columns=item_map).reset_index()
    return wide


def compute_ratios(stock_id: str, start_date: str = "2023-01-01") -> pd.DataFrame:
    income_raw = fetch_statement("TaiwanStockFinancialStatements", stock_id, start_date)
    balance_raw = fetch_statement("TaiwanStockBalanceSheet", stock_id, start_date)

    income = pivot_items(income_raw, INCOME_ITEMS)
    balance = pivot_items(balance_raw, BALANCE_ITEMS)

    if income.empty or balance.empty:
        return pd.DataFrame()

    merged = pd.merge(income, balance, on='date', how='inner')
    if merged.empty:
        return pd.DataFrame()

    merged = merged.sort_values('date').reset_index(drop=True)

    required_cols = ['net_income', 'total_equity', 'gross_profit', 'revenue',
                      'op_income', 'total_assets']
    for col in required_cols:
        if col not in merged.columns:
            return pd.DataFrame()

    merged['roe']            = merged['net_income'] / merged['total_equity']
    merged['gross_margin']   = merged['gross_profit'] / merged['revenue']
    merged['op_margin']      = merged['op_income'] / merged['revenue']
    merged['net_margin']     = merged['net_income'] / merged['revenue']
    merged['asset_turnover'] = merged['revenue'] / merged['total_assets']
    merged['fin_leverage']   = merged['total_assets'] / merged['total_equity']
    merged['rd_ratio']       = 0.0   # FinMind免費版無研發費用明細，預設0

    if 'inventories' in merged.columns:
        merged['inv_turnover'] = merged['revenue'] / merged['inventories'].replace(0, pd.NA)
    else:
        merged['inv_turnover'] = 0.0

    merged['stock_id'] = stock_id
    merged['publish_date'] = merged['date']
    merged['qoq'] = merged['revenue'].pct_change()

    keep = ['stock_id','publish_date','roe','gross_margin','op_margin',
            'net_margin','asset_turnover','fin_leverage','qoq','rd_ratio','inv_turnover']
    return merged[keep].dropna(subset=['roe','gross_margin'])


def save_fundamentals(conn, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    rows = df.to_dict('records')
    conn.executemany("""
        INSERT OR IGNORE INTO fundamentals
            (stock_id, publish_date, roe, gross_margin, op_margin,
             net_margin, asset_turnover, fin_leverage, qoq, rd_ratio, inv_turnover)
        VALUES
            (:stock_id, :publish_date, :roe, :gross_margin, :op_margin,
             :net_margin, :asset_turnover, :fin_leverage, :qoq, :rd_ratio, :inv_turnover)
    """, rows)
    conn.commit()
    return len(rows)


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)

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

    # 方案二：先查詢每支股票目前財報最新日期，跳過已是2026年的
    existing = pd.read_sql("""
        SELECT stock_id, MAX(publish_date) as latest
        FROM fundamentals GROUP BY stock_id
    """, conn)
    latest_map = dict(zip(existing['stock_id'], existing['latest']))

    logger.info(f"準備更新 {len(ids)} 支科技股財報（2023年至今）...")
    total = 0
    skipped = 0

    for i, sid in enumerate(ids, 1):
        if latest_map.get(sid, '') >= '2026-01-01':
            skipped += 1
            continue

        df = compute_ratios(sid, start_date="2023-01-01")
        saved = save_fundamentals(conn, df)
        total += saved

        if i % 50 == 0:
            logger.info(f"[{i}/{len(ids)}] 已儲存 {total:,} 筆，已跳過 {skipped} 支（已是最新）")

        time.sleep(0.6)

    conn.close()
    logger.info(f"財報更新完成：新增 {total:,} 筆，跳過 {skipped} 支已是最新")
    print(f"\n✓ 完成！共新增 {total:,} 筆財報資料，跳過 {skipped} 支已更新的股票")