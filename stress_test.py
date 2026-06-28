"""
stress_test.py — 壓力測試：驗證模型在「大盤大跌日」隔天產生的BUY/SELL訊號，
真實歷史命中率是多少。

用法：
  python stress_test.py --threshold -0.03   # 大盤單日跌幅超過3%的日子
"""

import argparse
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

FEATURES_PATH = Path("data/features.parquet")
MODEL_PATH    = Path("data/model.pkl")

NON_FEATURE_COLS = {
    "date", "stock_id", "close", "volume", "change_pct",
    "turnover", "forward_return", "label"
}


def load_model():
    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)
    return saved["model"], saved["feature_cols"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=-0.03,
                        help="大盤單日跌幅門檻，預設-0.03代表跌超過3%%")
    parser.add_argument("--confidence", type=float, default=0.70,
                        help="模型判斷BUY/SELL的信心門檻")
    args = parser.parse_args()

    print("載入特徵資料...")
    df = pd.read_parquet(FEATURES_PATH)

    print("載入訓練好的模型...")
    model, feature_cols = load_model()

    # 找出大盤大跌的所有交易日（用twii_change欄位）
    crash_days = df[df["twii_change"] <= args.threshold]["date"].unique()
    crash_days = sorted(crash_days)

    print(f"\n找到 {len(crash_days)} 個「大盤單日跌幅 ≤ {args.threshold:.0%}」的歷史交易日")
    if len(crash_days) == 0:
        print("沒有符合條件的日子，請調整 --threshold 參數")
        return

    print(f"前5個範例：{[str(d)[:10] for d in crash_days[:5]]}")

    # 取出這些大跌日當天，所有股票的特徵列（這天的特徵 + 已知的3天後真實label）
    crash_rows = df[df["date"].isin(crash_days)].copy()
    crash_rows = crash_rows.dropna(subset=["label"])

    print(f"\n這些大跌日，共有 {len(crash_rows):,} 筆個股樣本（含已知真實結果）")

    # 用模型對這些樣本重新predict
    X = crash_rows[feature_cols].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.fillna(0).replace([np.inf, -np.inf], 0)

    proba = model.predict_proba(X)
    crash_rows["buy_prob"]  = proba[:, 2]
    crash_rows["sell_prob"] = proba[:, 0]
    crash_rows["hold_prob"] = proba[:, 1]
    crash_rows["pred"]      = model.predict(X)
    crash_rows["confidence"] = crash_rows[["buy_prob","sell_prob","hold_prob"]].max(axis=1)

    # 篩選出模型在這些大跌日，給出高信心度BUY的樣本
    buy_signals = crash_rows[
        (crash_rows["pred"] == 2) &
        (crash_rows["confidence"] >= args.confidence)
    ]
    sell_signals = crash_rows[
        (crash_rows["pred"] == 0) &
        (crash_rows["confidence"] >= args.confidence)
    ]

    print(f"\n{'='*60}")
    print(f"  壓力測試結果：大盤大跌日（跌幅≤{args.threshold:.0%}）")
    print(f"  信心門檻：{args.confidence:.0%}")
    print(f"{'='*60}")

    if len(buy_signals) > 0:
        buy_hit = (buy_signals["label"] == 2).sum()
        buy_precision = buy_hit / len(buy_signals)
        print(f"\n🟢 BUY訊號：{len(buy_signals)} 筆")
        print(f"   真實命中（事後確實漲≥5%）：{buy_hit} 筆")
        print(f"   真實精確率（precision）：{buy_precision:.1%}")
    else:
        print(f"\n🟢 BUY訊號：0 筆（在這些大跌日，模型沒有給出高信心BUY訊號）")

    if len(sell_signals) > 0:
        sell_hit = (sell_signals["label"] == 0).sum()
        sell_precision = sell_hit / len(sell_signals)
        print(f"\n🔴 SELL訊號：{len(sell_signals)} 筆")
        print(f"   真實命中（事後確實跌≥5%）：{sell_hit} 筆")
        print(f"   真實精確率（precision）：{sell_precision:.1%}")
    else:
        print(f"\n🔴 SELL訊號：0 筆（在這些大跌日，模型沒有給出高信心SELL訊號）")

    # 對照：整體（非大跌日）的BUY精確率，作為基準比較
    normal_rows = df[~df["date"].isin(crash_days)].dropna(subset=["label"]).copy()
    if len(normal_rows) > 50000:
        normal_rows = normal_rows.sample(50000, random_state=42)  # 抽樣加速

    X_n = normal_rows[feature_cols].copy()
    for col in X_n.columns:
        X_n[col] = pd.to_numeric(X_n[col], errors="coerce")
    X_n = X_n.fillna(0).replace([np.inf, -np.inf], 0)

    proba_n = model.predict_proba(X_n)
    normal_rows["pred"] = model.predict(X_n)
    normal_rows["confidence"] = proba_n.max(axis=1)

    normal_buy = normal_rows[
        (normal_rows["pred"] == 2) &
        (normal_rows["confidence"] >= args.confidence)
    ]
    if len(normal_buy) > 0:
        normal_buy_precision = (normal_buy["label"] == 2).sum() / len(normal_buy)
        print(f"\n{'─'*60}")
        print(f"  對照組（非大跌日）BUY精確率：{normal_buy_precision:.1%}")
        print(f"  （抽樣 {len(normal_rows):,} 筆樣本作為基準對照）")
        print(f"{'─'*60}")

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    main()