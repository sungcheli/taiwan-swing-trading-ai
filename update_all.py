"""
update_all.py — 一鍵執行所有資料更新
每天收盤後執行這個腳本就好！
"""

import subprocess
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

def run(cmd, name):
    logger.info(f"開始執行：{name}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode == 0:
        logger.info(f"✓ {name} 完成")
    else:
        logger.warning(f"✗ {name} 失敗")

today = datetime.now()
day     = today.day
weekday = today.weekday()  # 0=週一

# ── 每天執行 ──────────────────────────────────────────────────────────
run("python pipeline.py --mode daily", "股價+法人更新")

# ── 每月10號以後執行（月營收）────────────────────────────────────────
if day >= 10:
    run("python revenue_fetcher.py", "月營收更新")
else:
    logger.info(f"今天是{day}號，月營收更新跳過（10號後才執行）")

# ── 每週一執行（融資融券）────────────────────────────────────────────
if weekday == 0:
    run("python margin_fetcher.py", "融資融券更新")
else:
    logger.info(f"今天是週{['一','二','三','四','五','六','日'][weekday]}，融資融券更新跳過（週一才執行）")

# ── 每天執行特徵重建 ──────────────────────────────────────────────────
run("python features.py", "特徵重建")

print("\n✓ 所有更新完成！")
print("  下一步執行：python model.py --mode predict --confidence 0.70")