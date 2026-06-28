"""
cleanup.py — 刪除非科技股資料，釋放硬碟空間
保留：半導體、電子、通信、光電、資訊服務、數位雲端等科技AI相關產業
刪除：金融、建材、紡織、鋼鐵、食品等非科技產業
"""

import sqlite3
import os
from pathlib import Path

TECH_INDUSTRIES = (
    '半導體業', '電子工業', '電子零組件業',
    '電腦及週邊設備業', '通信網路業', '光電業',
    '資訊服務業', '數位雲端類', '數位雲端',
    '其他電子類', '其他電子業'
)

conn = sqlite3.connect('data/taiwan_stocks.db')

print("=== 開始清理非科技股資料 ===")
print()

# 1. 找出非科技股的股票代號
non_tech = conn.execute(f"""
    SELECT DISTINCT stock_id FROM stock_info
    WHERE industry_category NOT IN {TECH_INDUSTRIES}
    AND stock_id NOT LIKE '00%'
""").fetchall()
non_tech_ids = [r[0] for r in non_tech]
print(f"非科技個股數：{len(non_tech_ids)} 支")

# 2. 刪除 stock_prices 中的非科技股
print("刪除股價資料中...")
conn.execute(f"""
    DELETE FROM stock_prices
    WHERE stock_id IN (
        SELECT stock_id FROM stock_info
        WHERE industry_category NOT IN {TECH_INDUSTRIES}
        AND stock_id NOT LIKE '00%'
    )
""")
deleted_prices = conn.total_changes
print(f"  已刪除 {deleted_prices:,} 筆股價資料")

# 3. 刪除 institutional 中的非科技股
print("刪除法人資料中...")
conn.execute(f"""
    DELETE FROM institutional
    WHERE stock_id IN (
        SELECT stock_id FROM stock_info
        WHERE industry_category NOT IN {TECH_INDUSTRIES}
        AND stock_id NOT LIKE '00%'
    )
""")
print(f"  已刪除法人資料")

# 4. 刪除 fundamentals 中的非科技股
try:
    conn.execute(f"""
        DELETE FROM fundamentals
        WHERE stock_id IN (
            SELECT stock_id FROM stock_info
            WHERE industry_category NOT IN {TECH_INDUSTRIES}
            AND stock_id NOT LIKE '00%'
        )
    """)
    print(f"  已刪除財報資料")
except:
    pass

conn.commit()

# 5. VACUUM 壓縮資料庫（真正釋放空間）
print("\nVACUUM 壓縮資料庫（需要幾分鐘）...")
conn.execute("VACUUM")
conn.close()
print("壓縮完成！")

# 6. 刪除不再需要的 CSV 檔案
csv_files = [
    'data/spdata.csv',
    'data/spdata_test.csv',
    'data/training_data2.csv',
    'data/semiconductor.csv',
]
print("\n刪除原始 CSV 檔案...")
for f in csv_files:
    p = Path(f)
    if p.exists():
        size = p.stat().st_size / 1024 / 1024
        p.unlink()
        print(f"  已刪除 {f}  ({size:.0f} MB)")

# 7. 最終統計
print("\n=== 清理完成 ===")
conn2 = sqlite3.connect('data/taiwan_stocks.db')
row = conn2.execute("""
    SELECT COUNT(*), COUNT(DISTINCT stock_id), MIN(date), MAX(date)
    FROM stock_prices
""").fetchone()
print(f"  剩餘股價資料：{row[0]:,} 筆  {row[1]:,} 支股票")
print(f"  日期範圍：{row[2]} → {row[3]}")
conn2.close()

db_size = Path('data/taiwan_stocks.db').stat().st_size / 1024 / 1024
feat_size = Path('data/features.parquet').stat().st_size / 1024 / 1024
print(f"  資料庫大小：{db_size:.0f} MB")
print(f"  特徵檔大小：{feat_size:.0f} MB")
print(f"  預計總大小：{(db_size+feat_size)/1024:.2f} GB")