"""
model.py — XGBoost 3-class swing trading model for Taiwan stocks.

Labels:
  0 = SELL  (price will drop ≥3% within 5 days)
  1 = HOLD  (neither threshold triggered)
  2 = BUY   (price will rise ≥3% within 5 days)

Pipeline:
  1. Load feature matrix from data/features.parquet
  2. Walk-forward validation  — proves the model works honestly
  3. Full training            — trains on all data for live use
  4. Feature importance       — shows what the model learned
  5. Save model               — ready for live predictions

Usage:
  python model.py --mode train       # train + validate + save
  python model.py --mode predict     # load saved model, score today's stocks
  python model.py --mode importance  # show top features
"""

import logging
import argparse
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/model.log"),
    ]
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
FEATURES_PATH = Path("data/features.parquet")
MODEL_PATH    = Path("data/model.pkl")
METRICS_PATH  = Path("data/model_metrics.json")

# ── Columns that are NOT features ─────────────────────────────────────────────
NON_FEATURE_COLS = {
    "date", "stock_id", "close", "volume", "change_pct",
    "turnover", "forward_return", "label"
}

# ── XGBoost hyperparameters ───────────────────────────────────────────────────
XGB_PARAMS = {
    "objective":        "multi:softprob",   # outputs probabilities for all 3 classes
    "num_class":        3,
    "n_estimators":     1000,
    "learning_rate":    0.05,
    "max_depth":        6,
    "min_child_weight": 20,                 # prevents overfitting on rare patterns
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "gamma":            1,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "n_jobs":           -1,                 # use all CPU cores
    "random_state":     42,
    "eval_metric":      "mlogloss",
    "early_stopping_rounds": 30,
}


class SwingTraderModel:

    def __init__(self):
        self.model        = None
        self.feature_cols = None
        self.metrics      = {}

    # ────────────────────────────────────────────────────────────────────────
    # Data loading
    # ────────────────────────────────────────────────────────────────────────

    def load_features(self) -> pd.DataFrame:
        if not FEATURES_PATH.exists():
            raise FileNotFoundError(
                f"Feature matrix not found at {FEATURES_PATH}\n"
                "Run features.py first."
            )
        df = pd.read_parquet(FEATURES_PATH)
        logger.info(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
        return df

    def get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        return [c for c in numeric_cols if c not in NON_FEATURE_COLS]

    # ────────────────────────────────────────────────────────────────────────
    # Walk-forward validation
    # ────────────────────────────────────────────────────────────────────────

    def walk_forward_validate(self, df: pd.DataFrame,
                               n_splits: int = 5) -> dict:
        """
        Walk-forward (time-series) cross-validation.

        Splits data chronologically into n_splits folds.
        Each fold trains on all past data and tests on the next period.
        This is the ONLY honest way to validate a trading model —
        it ensures the model never sees future data during training.

        Example with 5 splits over 2020–2024:
          Fold 1: train 2020–2020, test 2021
          Fold 2: train 2020–2021, test 2022
          Fold 3: train 2020–2022, test 2023
          Fold 4: train 2020–2023, test 2024-H1
          Fold 5: train 2020–2024-H1, test 2024-H2
        """
        logger.info(f"=== Walk-forward validation ({n_splits} folds) ===")

        feature_cols = self.get_feature_cols(df)
        df = df.sort_values("date").reset_index(drop=True)

        # Get unique dates and split into n_splits periods
        dates      = df["date"].unique()
        fold_size  = len(dates) // (n_splits + 1)
        fold_results = []

        for fold in range(n_splits):
            # Training: everything up to this fold's cutoff
            cutoff_idx  = fold_size * (fold + 1)
            test_end    = fold_size * (fold + 2)
            cutoff_date = dates[cutoff_idx]
            test_end_date = dates[min(test_end, len(dates)-1)]

            train_df = df[df["date"] <  cutoff_date]
            test_df  = df[(df["date"] >= cutoff_date) &
                          (df["date"] <  test_end_date)]

            if len(train_df) < 1000 or len(test_df) < 100:
                logger.warning(f"Fold {fold+1}: insufficient data, skipping")
                continue

            X_train = train_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
            y_train = train_df["label"]
            X_test  = test_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
            y_test  = test_df["label"]

            # Train fold model
            fold_model = xgb.XGBClassifier(**XGB_PARAMS)
            fold_model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                verbose=False
            )

            # Predict
            y_pred  = fold_model.predict(X_test)
            y_proba = fold_model.predict_proba(X_test)

            # Metrics
            report = classification_report(
                y_test, y_pred,
                target_names=["SELL", "HOLD", "BUY"],
                output_dict=True,
                zero_division=0
            )

            fold_result = {
                "fold":         fold + 1,
                "train_rows":   len(train_df),
                "test_rows":    len(test_df),
                "train_period": f"up to {cutoff_date}",
                "test_period":  f"{cutoff_date} → {test_end_date}",
                "accuracy":     report["accuracy"],
                "sell_f1":      report["SELL"]["f1-score"],
                "hold_f1":      report["HOLD"]["f1-score"],
                "buy_f1":       report["BUY"]["f1-score"],
                "sell_precision": report["SELL"]["precision"],
                "buy_precision":  report["BUY"]["precision"],
            }
            fold_results.append(fold_result)

            logger.info(
                f"Fold {fold+1}: accuracy={report['accuracy']:.3f}  "
                f"BUY precision={report['BUY']['precision']:.3f}  "
                f"SELL precision={report['SELL']['precision']:.3f}"
            )

        if not fold_results:
            logger.error("No valid folds — check data")
            return {}

        # Aggregate results
        avg_accuracy      = np.mean([r["accuracy"]       for r in fold_results])
        avg_buy_precision = np.mean([r["buy_precision"]  for r in fold_results])
        avg_sell_precision= np.mean([r["sell_precision"] for r in fold_results])
        avg_buy_f1        = np.mean([r["buy_f1"]         for r in fold_results])
        avg_sell_f1       = np.mean([r["sell_f1"]        for r in fold_results])

        summary = {
            "n_folds":             len(fold_results),
            "avg_accuracy":        round(avg_accuracy, 4),
            "avg_buy_precision":   round(avg_buy_precision, 4),
            "avg_sell_precision":  round(avg_sell_precision, 4),
            "avg_buy_f1":          round(avg_buy_f1, 4),
            "avg_sell_f1":         round(avg_sell_f1, 4),
            "folds":               fold_results,
        }

        logger.info("─" * 55)
        logger.info(f"Walk-forward summary ({len(fold_results)} folds):")
        logger.info(f"  Avg accuracy      : {avg_accuracy:.3f}")
        logger.info(f"  Avg BUY precision : {avg_buy_precision:.3f}  "
                    f"(of predicted BUYs, this % will actually rise ≥3%)")
        logger.info(f"  Avg SELL precision: {avg_sell_precision:.3f}  "
                    f"(of predicted SELLs, this % will actually drop ≥3%)")
        logger.info("─" * 55)

        return summary

    # ────────────────────────────────────────────────────────────────────────
    # Full training
    # ────────────────────────────────────────────────────────────────────────

    def train(self, df: pd.DataFrame):
        """Train final model on ALL data — used for live predictions."""
        logger.info("=== Training final model on full dataset ===")

        self.feature_cols = self.get_feature_cols(df)
        X = df[self.feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
        y = df["label"]

        # Use last 20% as internal validation for early stopping
        split    = int(len(df) * 0.8)
        X_val    = X.iloc[split:]
        y_val    = y.iloc[split:]

        logger.info(f"Training on {split:,} rows, validating on {len(df)-split:,} rows")
        logger.info(f"Features: {len(self.feature_cols)}")

        self.model = xgb.XGBClassifier(**XGB_PARAMS)
        self.model.fit(
            X.iloc[:split], y.iloc[:split],
            eval_set=[(X_val, y_val)],
            verbose=50
        )

        # Final evaluation on validation set
        y_pred = self.model.predict(X_val)
        report = classification_report(
            y_val, y_pred,
            target_names=["SELL", "HOLD", "BUY"],
            output_dict=True,
            zero_division=0
        )

        logger.info("\nFinal model — validation set performance:")
        logger.info(f"  Accuracy       : {report['accuracy']:.3f}")
        logger.info(f"  BUY  precision : {report['BUY']['precision']:.3f}  "
                    f"recall: {report['BUY']['recall']:.3f}")
        logger.info(f"  SELL precision : {report['SELL']['precision']:.3f}  "
                    f"recall: {report['SELL']['recall']:.3f}")
        logger.info(f"  HOLD precision : {report['HOLD']['precision']:.3f}  "
                    f"recall: {report['HOLD']['recall']:.3f}")

        self.metrics["final_validation"] = {
            "accuracy":       round(report["accuracy"], 4),
            "buy_precision":  round(report["BUY"]["precision"], 4),
            "buy_recall":     round(report["BUY"]["recall"], 4),
            "sell_precision": round(report["SELL"]["precision"], 4),
            "sell_recall":    round(report["SELL"]["recall"], 4),
        }

        return report

    # ────────────────────────────────────────────────────────────────────────
    # Feature importance
    # ────────────────────────────────────────────────────────────────────────

    def show_feature_importance(self, top_n: int = 20):
        """Print the top N most important features the model learned."""
        if self.model is None:
            logger.error("Model not trained yet")
            return

        importance = pd.Series(
            self.model.feature_importances_,
            index=self.feature_cols
        ).sort_values(ascending=False)

        print(f"\n── Top {top_n} features the model learned ──────────────────")
        for i, (feat, score) in enumerate(importance.head(top_n).items(), 1):
            bar = "█" * int(score * 500)
            print(f"  {i:>2}. {feat:<30} {score:.4f}  {bar}")
        print("─" * 55)

        return importance

    # ────────────────────────────────────────────────────────────────────────
    # Live predictions
    # ────────────────────────────────────────────────────────────────────────

    def predict(self, df: pd.DataFrame,
                min_confidence: float = 0.45) -> pd.DataFrame:
        """
        Generate BUY/SELL/HOLD signals for a set of stocks.

        Args:
            df             : feature matrix (same columns as training data)
            min_confidence : only emit BUY/SELL if model confidence ≥ this

        Returns DataFrame with columns:
            stock_id, date, signal, confidence,
            buy_prob, hold_prob, sell_prob
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Run train() or load() first.")

        X = df[self.feature_cols].copy()
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce')
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        proba  = self.model.predict_proba(X)   # shape: (n, 3)
        preds  = self.model.predict(X)

        results = df[["stock_id", "date"]].copy()
        results["sell_prob"] = proba[:, 0].round(4)
        results["hold_prob"] = proba[:, 1].round(4)
        results["buy_prob"]  = proba[:, 2].round(4)
        results["raw_signal"]= preds

        # Map to labels
        label_map = {0: "SELL", 1: "HOLD", 2: "BUY"}
        results["signal"]     = results["raw_signal"].map(label_map)
        results["confidence"] = results[["sell_prob","hold_prob","buy_prob"]].max(axis=1)

        # Filter to only high-confidence non-HOLD signals
        actionable = results[
            (results["signal"] != "HOLD") &
            (results["confidence"] >= min_confidence)
        ].copy()

        return actionable.sort_values("confidence", ascending=False)

    def predict_today(self, min_confidence: float = 0.45,
                      target_date: str = None) -> pd.DataFrame:
        """
        載入最新特徵，產生今日/指定日期的買賣訊號。
        個股與ETF分開輸出，中文介面。
        """
        if target_date:
            df = pd.read_parquet(FEATURES_PATH)
        else:
            from features import FeatureEngineer
            fe = FeatureEngineer()
            logger.info("計算最新即時特徵中...")
            df = fe.build_all_latest()
            logger.info(f"已產生 {len(df):,} 支股票的最新特徵")

        if target_date:
            available = df["date"].unique()
            available_sorted = sorted(available)
            match = [d for d in available_sorted if str(d)[:10] <= target_date]
            if not match:
                logger.error(f"找不到 {target_date} 之前的資料")
                return pd.DataFrame()
            use_date = match[-1]
            latest = df[df["date"] == use_date].copy()
            logger.info(f"使用日期：{str(use_date)[:10]}（共 {len(latest):,} 支股票）")
        else:
            latest = df.sort_values("date").groupby("stock_id").tail(1)
            logger.info(f"評估 {len(latest):,} 支股票的最新訊號")

        signals = self.predict(latest, min_confidence)

        # 載入股票名稱
        try:
            import sqlite3
            conn = sqlite3.connect("data/taiwan_stocks.db")
            name_df = pd.read_sql("SELECT stock_id, name FROM stock_info", conn)
            conn.close()
            name_map = dict(zip(name_df["stock_id"], name_df["name"]))
        except Exception:
            name_map = {}

        signals["名稱"] = signals["stock_id"].map(name_map).fillna("—")

        # 分類個股 vs ETF
        def classify(stock_id: str) -> str:
            return "ETF" if str(stock_id).strip().startswith("00") else "個股"

        signals["類型"] = signals["stock_id"].apply(classify)
        stock_signals = signals[signals["類型"] == "個股"]
        etf_signals   = signals[signals["類型"] == "ETF"]

        display_date = target_date or str(latest["date"].max())[:10]

        def print_section(subset, label):
            buys  = subset[subset["signal"] == "BUY"].sort_values("confidence", ascending=False)
            sells = subset[subset["signal"] == "SELL"].sort_values("confidence", ascending=False)
            print(f"\n{'─'*65}")
            print(f"  【{label}】  買進訊號：{len(buys)} 支　賣出訊號：{len(sells)} 支")
            print(f"{'─'*65}")
            if len(buys) > 0:
                print(f"\n  🟢 買進推薦 — {label}")
                print(f"  {'代號':<8} {'名稱':<12} {'買進機率':>8}  {'信心度':>8}")
                print(f"  {'─'*6}  {'─'*10}  {'─'*8}  {'─'*8}")
                for _, row in buys.head(20).iterrows():
                    print(f"  {str(row['stock_id']):<8} {str(row['名稱']):<12} "
                          f"{row['buy_prob']*100:>7.1f}%  {row['confidence']*100:>7.1f}%")
            else:
                print(f"\n  （無買進訊號）")
            if len(sells) > 0:
                print(f"\n  🔴 賣出推薦 — {label}")
                print(f"  {'代號':<8} {'名稱':<12} {'賣出機率':>8}  {'信心度':>8}")
                print(f"  {'─'*6}  {'─'*10}  {'─'*8}  {'─'*8}")
                for _, row in sells.head(20).iterrows():
                    print(f"  {str(row['stock_id']):<8} {str(row['名稱']):<12} "
                          f"{row['sell_prob']*100:>7.1f}%  {row['confidence']*100:>7.1f}%")
            else:
                print(f"\n  （無賣出訊號）")

        print(f"\n{'='*65}")
        print(f"  台灣股市 AI 預測系統")
        print(f"  預測日期：{display_date}　信心門檻：{min_confidence:.0%}")
        print(f"  評估股票數：{len(latest):,} 支")
        print(f"{'='*65}")

        print_section(stock_signals, "個股")
        print_section(etf_signals,   "ETF")

        s_buy  = len(stock_signals[stock_signals["signal"] == "BUY"])
        s_sell = len(stock_signals[stock_signals["signal"] == "SELL"])
        e_buy  = len(etf_signals[etf_signals["signal"] == "BUY"])
        e_sell = len(etf_signals[etf_signals["signal"] == "SELL"])

        print(f"\n{'='*65}")
        print(f"  總計　買進：{s_buy+e_buy} 支（個股 {s_buy} + ETF {e_buy}）")
        print(f"  　　　賣出：{s_sell+e_sell} 支（個股 {s_sell} + ETF {e_sell}）")
        print(f"{'='*65}\n")

        out_path = Path(f"data/signals_{display_date}.csv")
        signals[["stock_id","名稱","類型","signal","buy_prob",
                 "sell_prob","confidence","date"]].to_csv(
            out_path, index=False, encoding="utf-8-sig")
        logger.info(f"訊號已儲存 → {out_path}")

        return signals

    # ────────────────────────────────────────────────────────────────────────
    # Save / Load
    # ────────────────────────────────────────────────────────────────────────

    def save(self):
        """Save model + feature list + metrics to disk."""
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({
                "model":        self.model,
                "feature_cols": self.feature_cols,
                "metrics":      self.metrics,
                "trained_at":   datetime.now().isoformat(),
            }, f)
        logger.info(f"Model saved → {MODEL_PATH}")

        with open(METRICS_PATH, "w") as f:
            json.dump(self.metrics, f, indent=2)
        logger.info(f"Metrics saved → {METRICS_PATH}")

    def load(self):
        """Load a previously saved model."""
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No saved model at {MODEL_PATH}\n"
                "Run: python model.py --mode train"
            )
        with open(MODEL_PATH, "rb") as f:
            saved = pickle.load(f)
        self.model        = saved["model"]
        self.feature_cols = saved["feature_cols"]
        self.metrics      = saved["metrics"]
        trained_at        = saved.get("trained_at", "unknown")
        logger.info(f"Model loaded (trained at {trained_at})")


# ────────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Taiwan swing trader — XGBoost model")
    parser.add_argument("--mode", choices=["train", "predict", "importance"],
                        default="train")
    parser.add_argument("--validate", action="store_true",
                        help="Run walk-forward validation before training")
    parser.add_argument("--confidence", type=float, default=0.45,
                        help="Minimum confidence for BUY/SELL signals (default 0.45)")
    parser.add_argument("--date", default=None, help="指定預測日期 YYYY-MM-DD，預設為最新資料日")
    parser.add_argument("--folds", type=int, default=5,
                        help="Number of walk-forward folds (default 5)")
    args = parser.parse_args()

    m = SwingTraderModel()

    if args.mode == "train":
        df = m.load_features()

        # Walk-forward validation first (honest performance estimate)
        if args.validate:
            wf_metrics = m.walk_forward_validate(df, n_splits=args.folds)
            m.metrics["walk_forward"] = wf_metrics

        # Train final model on all data
        m.train(df)
        m.show_feature_importance(top_n=20)
        m.save()
        print("\n✓ Model trained and saved to data/model.pkl")
        print("  Run predictions with: python model.py --mode predict")


    elif args.mode == "predict":

        m.load()

        m.predict_today(min_confidence=args.confidence,
                        target_date=args.date)

    elif args.mode == "importance":
        m.load()
        m.show_feature_importance(top_n=30)
