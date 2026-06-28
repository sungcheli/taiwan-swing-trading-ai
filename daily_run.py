"""
daily_run.py — 每日自動執行入口
自動偵測資料缺口 → 補齊資料 → 重建特徵 → 產生選股結果
設計給 Windows 工作排程器每日自動呼叫，也可手動執行。
"""

import subprocess
import sqlite3
import logging
from datetime import datetime
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/daily_run.log", encoding="utf-8"),
    ]
)
logger = logging.getLogger(__name__)

DB_PATH = Path("data/taiwan_stocks.db")


def get_latest_db_date() -> str:
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT MAX(date) FROM stock_prices").fetchone()
    conn.close()
    return row[0] if row[0] else "2000-01-01"


def run(cmd: str, name: str) -> bool:
    logger.info(f"開始執行：{name}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode == 0:
        logger.info(f"完成：{name}")
        return True
    else:
        logger.warning(f"失敗（returncode={result.returncode}）：{name}")
        return False


def main():
    logger.info("=" * 60)
    logger.info("每日自動更新流程開始")
    logger.info("=" * 60)

    today = datetime.now().strftime("%Y-%m-%d")
    latest_db = get_latest_db_date()

    logger.info(f"今天日期：{today}")
    logger.info(f"資料庫最新日期：{latest_db}")

    gap_days = (datetime.strptime(today, "%Y-%m-%d") -
                datetime.strptime(latest_db, "%Y-%m-%d")).days

    if gap_days <= 0:
        logger.info("資料庫已是最新，無需補資料")
    else:
        logger.info(f"偵測到約 {gap_days} 天缺口，開始補齊...")
        run("python update_all.py", "資料更新（股價/法人/月營收/融資融券/期貨）")

    run("python features.py", "特徵矩陣重建")

    # 週一額外重訓模型（每週更新一次，避免每天都重訓太耗時）
    if datetime.now().weekday() == 0:
        run("python model.py --mode train --validate", "週一模型重訓")

    run("python model.py --mode predict --confidence 0.70", "產生選股結果")

    logger.info("=" * 60)
    logger.info("每日自動更新流程完成")
    logger.info("=" * 60)
    print("\n今日自動更新與選股完成！請查看 data/signals_*.csv")


if __name__ == "__main__":
    main()