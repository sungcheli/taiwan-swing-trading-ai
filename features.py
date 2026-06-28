"""
features.py — Feature engineering for the Taiwan swing trading AI model.

Takes raw OHLCV + institutional data from the database and produces
a rich feature matrix ready for XGBoost training.

Feature groups (80+ total):
  1. Trend         — moving averages, MA crossovers, price position
  2. Momentum      — RSI, MACD, Rate of Change, Williams %R
  3. Volatility    — Bollinger Bands, ATR, historical volatility
  4. Volume        — volume ratios, OBV, volume momentum
  5. Institutional — 三大法人 net flows, momentum, accumulation streaks
  6. Labels        — target: will price rise ≥2% within 5 trading days?

Usage:
  from features import FeatureEngineer
  fe = FeatureEngineer()
  df = fe.build(stock_id="2330")        # one stock
  df = fe.build_all(limit=50)           # all stocks in DB
"""

import logging
import numpy as np
import pandas as pd
import sqlite3
import yfinance as yf
from pathlib import Path

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / "data" / "taiwan_stocks.db"

# ── Label configuration ───────────────────────────────────────────────────────
LABEL_HORIZON        = 3     # look-ahead trading days
LABEL_BUY_THRESHOLD  = 0.05  # +3% → BUY (label = 2)
LABEL_SELL_THRESHOLD = 0.05  # -3% → SELL (label = 0)
# label = 1 means HOLD (neither triggered)   # +2% return = positive signal (1), else 0


class FeatureEngineer:

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path

    # ────────────────────────────────────────────────────────────────────────
    # Data loading
    # ────────────────────────────────────────────────────────────────────────

    def _load_prices(self, stock_id: str) -> pd.DataFrame:
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql("""
            SELECT date, open, high, low, close, volume, change_pct, turnover
            FROM   stock_prices
            WHERE  stock_id = ?
            ORDER  BY date
        """, conn, params=(stock_id,), parse_dates=["date"])
        conn.close()
        return df

    def _load_institutional(self, stock_id: str) -> pd.DataFrame:
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql("""
            SELECT date, foreign_net, trust_net, dealer_net, total_net
            FROM   institutional
            WHERE  stock_id = ?
            ORDER  BY date
        """, conn, params=(stock_id,), parse_dates=["date"])
        conn.close()
        return df

    def _load_all_stock_ids(self) -> list[str]:
        conn = sqlite3.connect(self.db_path)
        ids = pd.read_sql("""
            SELECT DISTINCT p.stock_id
            FROM stock_prices p
            JOIN stock_info i ON p.stock_id = i.stock_id
            WHERE i.industry_category IN (
                '半導體業',
                '電子工業',
                '電子零組件業',
                '電腦及週邊設備業',
                '通信網路業',
                '光電業',
                '資訊服務業',
                '數位雲端類',
                '數位雲端',
                '其他電子類',
                '其他電子業'
            )
            AND p.stock_id NOT LIKE '00%'
            AND length(p.stock_id) = 4
        """, conn)
        conn.close()
        logger.info(f"科技AI相關股票：{len(ids)} 支")
        return ids["stock_id"].tolist()

    # ────────────────────────────────────────────────────────────────────────
    # Feature groups
    # ────────────────────────────────────────────────────────────────────────

    def _load_market_trend(self) -> pd.DataFrame:
        """載入大盤趨勢 + 美股指標作為外部特徵"""
        try:
            # ── 台灣加權指數 ──────────────────────────────────────────
            twii = yf.download("^TWII", start="2010-01-01",
                               progress=False, auto_adjust=True)
            twii = twii.reset_index()
            twii.columns = [c[0] if isinstance(c, tuple) else c
                            for c in twii.columns]
            twii['date'] = pd.to_datetime(twii['Date'])
            c = twii['Close']
            twii['twii_sma20']      = c.rolling(20).mean()
            twii['twii_sma60']      = c.rolling(60).mean()
            twii['twii_vs_sma20']   = (c - twii['twii_sma20']) / twii['twii_sma20']
            twii['twii_vs_sma60']   = (c - twii['twii_sma60']) / twii['twii_sma60']
            delta = c.diff()
            gain  = delta.clip(lower=0)
            loss  = (-delta).clip(lower=0)
            avg_g = gain.ewm(com=13, adjust=False).mean()
            avg_l = loss.ewm(com=13, adjust=False).mean()
            twii['twii_rsi']        = 100 - (100 / (1 + avg_g / avg_l.replace(0, np.nan)))
            twii['twii_change']     = c.pct_change()
            twii['twii_roc5']       = c.pct_change(5)
            twii['twii_bull']       = (
                (c > twii['twii_sma20']) &
                (twii['twii_sma20'] > twii['twii_sma60'])
            ).astype(int)
            twii['twii_new_high20'] = (c >= c.rolling(20).max()).astype(int)
            twii_cols = ['date','twii_vs_sma20','twii_vs_sma60','twii_rsi',
                         'twii_change','twii_roc5','twii_bull','twii_new_high20']
            result = twii[twii_cols].dropna()

            # ── 美股指標（前一日收盤，對齊台股開盤）────────────────────
            us_symbols = {
                '^SOX': 'sox',
                '^IXIC': 'nasdaq',
                '^GSPC': 'sp500',
                '^VIX': 'vix',
                'TSM': 'tsm',
                'TWD=X': 'usdtwd',  # USD/TWD 匯率
            }

            for symbol, name in us_symbols.items():
                try:
                    df_us = yf.download(symbol, start="2010-01-01",
                                        progress=False, auto_adjust=True)
                    df_us = df_us.reset_index()
                    df_us.columns = [c[0] if isinstance(c, tuple) else c
                                     for c in df_us.columns]
                    df_us['date'] = pd.to_datetime(df_us['Date'])
                    us_c = df_us['Close']

                    # 前一日漲跌幅（美股昨晚 → 台股今天）
                    df_us[f'{name}_chg']   = us_c.pct_change()
                    df_us[f'{name}_chg5']  = us_c.pct_change(5)

                    # VIX 特殊處理（高VIX = 恐慌 = 台股偏空）
                    if name == 'vix':
                        df_us[f'{name}_high'] = (us_c > 25).astype(int)
                        df_us[f'{name}_level'] = us_c
                        us_keep = ['date', f'{name}_chg', f'{name}_level',
                                   f'{name}_high']
                    elif name == 'usdtwd':
                        # 台幣升值（匯率下降）= 外資傾向買進
                        df_us[f'{name}_chg'] = us_c.pct_change()
                        df_us[f'{name}_level'] = us_c
                        df_us[f'{name}_strong'] = (us_c.pct_change() < -0.002).astype(int)  # 台幣升值
                        df_us[f'{name}_weak'] = (us_c.pct_change() > 0.002).astype(int)  # 台幣貶值
                        us_keep = ['date', f'{name}_chg', f'{name}_level',
                                   f'{name}_strong', f'{name}_weak']
                    else:
                        # 相對20日均線位置
                        df_us[f'{name}_vs_sma20'] = (
                                (us_c - us_c.rolling(20).mean()) /
                                us_c.rolling(20).mean()
                        )
                        us_keep = ['date', f'{name}_chg', f'{name}_chg5',
                                   f'{name}_vs_sma20']

                    # 日期向前移一天（美股昨晚對應台股今天）
                    df_us_keep = df_us[us_keep].copy()
                    df_us_keep['date'] = df_us_keep['date'] + pd.Timedelta(days=1)

                    result = result.merge(df_us_keep, on='date', how='left')
                    logger.info(f"  {name} 指標載入完成")

                except Exception as e:
                    logger.warning(f"  {name} 載入失敗：{e}")
                    continue

            # 填補假日空缺（美股休市日用前一天的值）
            us_feature_cols = [c for c in result.columns
                               if c != 'date' and not c.startswith('twii_')]
            result[us_feature_cols] = result[us_feature_cols].ffill()

            logger.info(f"大盤+美股特徵：{len(result)} 天，{len(result.columns)-1} 個指標")
            return result.dropna(subset=['twii_vs_sma20'])

        except Exception as e:
            logger.warning(f"大盤資料載入失敗：{e}")
            return pd.DataFrame()

    def _load_fundamentals(self, stock_id: str) -> pd.DataFrame:
        """
        載入財報資料，並用 publish_date 對齊交易日。
        財報是季度資料，每個交易日使用最近一次發布的財報數值。
        """
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql("""
            SELECT publish_date, roe, gross_margin, op_margin,
                   net_margin, asset_turnover, fin_leverage,
                   qoq, rd_ratio, inv_turnover
            FROM fundamentals
            WHERE stock_id = ?
            ORDER BY publish_date
        """, conn, params=(stock_id,))
        conn.close()

        if df.empty:
            return pd.DataFrame()

        df['publish_date'] = pd.to_datetime(df['publish_date'])

        # 計算季度成長率
        df['roe_qoq_growth'] = df['roe'].pct_change()
        df['gross_margin_trend'] = df['gross_margin'].pct_change()
        df['op_margin_trend'] = df['op_margin'].pct_change()
        df['revenue_growth'] = df['qoq']

        # 財報品質分數（ROE高+毛利率高+負債低）
        df['fundamental_score'] = (
                df['roe'].rank(pct=True) * 0.4 +
                df['gross_margin'].rank(pct=True) * 0.3 +
                (1 - df['fin_leverage'].rank(pct=True)) * 0.3
        )

        return df



    def _load_monthly_revenue(self, stock_id: str) -> pd.DataFrame:
        """載入月營收資料"""
        try:
            conn = sqlite3.connect(self.db_path)
            tables = pd.read_sql(
                "SELECT name FROM sqlite_master WHERE type='table'",
                conn
            )['name'].tolist()
            if 'monthly_revenue' not in tables:
                conn.close()
                return pd.DataFrame()
            df = pd.read_sql("""
                            SELECT date, revenue, yoy as revenue_yoy
                            FROM monthly_revenue
                            WHERE stock_id = ?
                            ORDER BY date
                        """, conn, params=(stock_id,))
            conn.close()
            if df.empty:
                return pd.DataFrame()
            df['date'] = pd.to_datetime(df['date'])
            df['revenue_accel'] = df['revenue_yoy'].diff()
            df['revenue_positive'] = (df['revenue_yoy'] > 0).astype(int)
            return df[['date', 'revenue_yoy', 'revenue_accel', 'revenue_positive']]
        except Exception as e:
            logger.warning(f"{stock_id} 月營收載入失敗：{e}")
            return pd.DataFrame()

    def _load_margin(self, stock_id: str) -> pd.DataFrame:
        """載入融資融券資料"""
        try:
            conn = sqlite3.connect(self.db_path)
            tables = pd.read_sql(
                "SELECT name FROM sqlite_master WHERE type='table'",
                conn
            )['name'].tolist()
            if 'margin_trading' not in tables:
                conn.close()
                return pd.DataFrame()
            df = pd.read_sql("""
                SELECT date, margin_balance, short_balance,
                       margin_buy, margin_sell,
                       short_buy, short_sell
                FROM margin_trading
                WHERE stock_id = ?
                ORDER BY date
            """, conn, params=(stock_id,))
            conn.close()
            if df.empty:
                return pd.DataFrame()

            df['date'] = pd.to_datetime(df['date'])

            # 融資餘額變化率（增加=散戶槓桿增加=過熱警訊）
            df['margin_chg'] = df['margin_balance'].pct_change()
            df['margin_chg5'] = df['margin_balance'].pct_change(5)

            # 融券餘額變化率（增加=空頭壓力增加）
            df['short_chg'] = df['short_balance'].pct_change()

            # 融資融券比（高比值=散戶偏多=反向訊號）
            df['margin_short_ratio'] = (
                    df['margin_balance'] /
                    (df['short_balance'].replace(0, np.nan))
            )

            # 當日融資買超（淨買入）
            df['margin_net'] = df['margin_buy'] - df['margin_sell']
            df['short_net'] = df['short_sell'] - df['short_buy']

            keep = ['date', 'margin_chg', 'margin_chg5', 'short_chg',
                    'margin_short_ratio', 'margin_net', 'short_net']
            return df[keep]
        except Exception as e:
            logger.warning(f"{stock_id} 融資融券載入失敗：{e}")
            return pd.DataFrame()

    def _load_industry_strength(self, stock_id: str) -> pd.DataFrame:
        """
        計算個股相對同產業的強度。
        個股漲跌幅 vs 同產業平均漲跌幅，找出產業中的領頭羊。
        """
        try:
            conn = sqlite3.connect(self.db_path)

            # 取得該股票的產業別
            industry = conn.execute("""
                SELECT industry_category FROM stock_info
                WHERE stock_id = ?
            """, (stock_id,)).fetchone()

            if not industry:
                conn.close()
                return pd.DataFrame()

            industry_cat = industry[0]

            # 取得同產業所有股票的每日漲跌幅平均
            df_ind = pd.read_sql("""
                SELECT p.date,
                       AVG((p.close - LAG(p.close) OVER (PARTITION BY p.stock_id ORDER BY p.date))
                           / LAG(p.close) OVER (PARTITION BY p.stock_id ORDER BY p.date)) as ind_avg_chg
                FROM stock_prices p
                JOIN stock_info i ON p.stock_id = i.stock_id
                WHERE i.industry_category = ?
                AND p.stock_id NOT LIKE '00%'
                AND length(p.stock_id) = 4
                GROUP BY p.date
                ORDER BY p.date
            """, conn, params=(industry_cat,))
            conn.close()

            if df_ind.empty:
                return pd.DataFrame()

            df_ind['date'] = pd.to_datetime(df_ind['date'])

            # 產業動能指標
            df_ind['ind_momentum_5'] = df_ind['ind_avg_chg'].rolling(5).mean()
            df_ind['ind_momentum_20'] = df_ind['ind_avg_chg'].rolling(20).mean()
            df_ind['ind_bull'] = (df_ind['ind_momentum_5'] > 0).astype(int)

            return df_ind[['date', 'ind_avg_chg', 'ind_momentum_5',
                           'ind_momentum_20', 'ind_bull']].dropna()

        except Exception as e:
            logger.warning(f"{stock_id} 產業強度載入失敗：{e}")
            return pd.DataFrame()

    def _load_futures(self) -> pd.DataFrame:
        """載入外資台指期淨部位（大盤層級，非個股）"""
        try:
            conn = sqlite3.connect(self.db_path)
            tables = pd.read_sql(
                "SELECT name FROM sqlite_master WHERE type='table'",
                conn
            )['name'].tolist()
            if 'futures_institutional' not in tables:
                conn.close()
                return pd.DataFrame()

            df = pd.read_sql("""
                SELECT date, foreign_net, trust_net,
                       foreign_long, foreign_short
                FROM futures_institutional
                ORDER BY date
            """, conn)
            conn.close()

            if df.empty:
                return pd.DataFrame()

            df['date'] = pd.to_datetime(df['date'])

            # 外資期貨淨多單變化
            df['fut_foreign_net_chg'] = df['foreign_net'].diff()
            df['fut_foreign_net_5'] = df['foreign_net'].rolling(5).mean()

            # 外資期貨多空比
            df['fut_long_short_ratio'] = (
                    df['foreign_long'] /
                    (df['foreign_short'].replace(0, np.nan))
            )

            # 外資期貨偏多訊號
            df['fut_foreign_bull'] = (df['foreign_net'] > 0).astype(int)
            df['fut_foreign_bull_5'] = (df['fut_foreign_net_5'] > 0).astype(int)

            df = df.rename(columns={'foreign_net': 'fut_foreign_net'})
            keep = ['date', 'fut_foreign_net', 'fut_foreign_net_chg',
                    'fut_foreign_net_5', 'fut_long_short_ratio',
                    'fut_foreign_bull', 'fut_foreign_bull_5']
            return df[keep].dropna()

        except Exception as e:
            logger.warning(f"期貨法人載入失敗：{e}")
            return pd.DataFrame()

    def _trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Moving averages, crossovers, price position within range."""
        c = df["close"]
        for w in [5, 10, 20, 60]:
            df[f"sma_{w}"] = c.rolling(w).mean()
        for w in [12, 26]:
            df[f"ema_{w}"] = c.ewm(span=w, adjust=False).mean()
        df["price_vs_sma5"]  = (c - df["sma_5"])  / df["sma_5"]
        df["price_vs_sma20"] = (c - df["sma_20"]) / df["sma_20"]
        df["price_vs_sma60"] = (c - df["sma_60"]) / df["sma_60"]
        df["sma5_vs_sma20"]  = (df["sma_5"]  - df["sma_20"]) / df["sma_20"]
        df["sma20_vs_sma60"] = (df["sma_20"] - df["sma_60"]) / df["sma_60"]
        df["golden_cross"] = (
            (df["sma_5"] > df["sma_20"]) &
            (df["sma_5"].shift(1) <= df["sma_20"].shift(1))
        ).astype(int)
        df["dist_52w_high"] = (c - c.rolling(252, min_periods=20).max()) / c.rolling(252, min_periods=20).max()
        df["dist_52w_low"] = (c - c.rolling(252, min_periods=20).min()) / c.rolling(252, min_periods=20).min()

        # 股價創N日新高/新低突破訊號
        df["new_high_20"] = (c >= c.rolling(20).max().shift(1)).astype(int)
        df["new_high_60"] = (c >= c.rolling(60).max().shift(1)).astype(int)
        df["new_high_120"] = (c >= c.rolling(120).max().shift(1)).astype(int)
        df["new_low_20"] = (c <= c.rolling(20).min().shift(1)).astype(int)
        df["new_low_60"] = (c <= c.rolling(60).min().shift(1)).astype(int)


        # 個股相對大盤強弱（RS）
        stock_ret20 = c.pct_change(20)
        stock_ret60 = c.pct_change(60)
        if 'twii_vs_sma20' in df.columns:
            df['rs_vs_market_20'] = stock_ret20 - df['twii_vs_sma20']
        df['stock_ret20']   = stock_ret20
        df['stock_ret60']   = stock_ret60
        df['momentum_diff'] = stock_ret20 - stock_ret60

        # 週線/月線特徵
        df['weekly_return']  = c.pct_change(5)
        df['weekly_range']   = (df['high'].rolling(5).max() - df['low'].rolling(5).min()) / c if 'high' in df.columns else np.nan
        df['monthly_return'] = c.pct_change(20)

        return df

    def _momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """RSI, MACD, Rate-of-Change, Williams %R, Stochastic."""
        c = df["close"]
        h = df["high"]
        lo = df["low"]

        # ── RSI ──────────────────────────────────────────────────────────────
        delta = c.diff()
        gain  = delta.clip(lower=0)
        loss  = (-delta).clip(lower=0)
        avg_g = gain.ewm(com=13, adjust=False).mean()
        avg_l = loss.ewm(com=13, adjust=False).mean()
        rs    = avg_g / avg_l.replace(0, np.nan)
        df["rsi_14"] = 100 - (100 / (1 + rs))

        # RSI zones (useful direct signal for model)
        df["rsi_oversold"]   = (df["rsi_14"] < 30).astype(int)
        df["rsi_overbought"] = (df["rsi_14"] > 70).astype(int)

        # ── MACD ─────────────────────────────────────────────────────────────
        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        df["macd"]        = ema12 - ema26
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
        df["macd_hist"]   = df["macd"] - df["macd_signal"]

        # MACD crossover: histogram just flipped positive
        df["macd_cross_up"] = (
            (df["macd_hist"] > 0) & (df["macd_hist"].shift(1) <= 0)
        ).astype(int)

        # ── Rate of Change ───────────────────────────────────────────────────
        for w in [5, 10, 20]:
            df[f"roc_{w}"] = c.pct_change(w)

        # ── Williams %R ──────────────────────────────────────────────────────
        highest_high = h.rolling(14).max()
        lowest_low   = lo.rolling(14).min()
        df["williams_r"] = -100 * (highest_high - c) / (highest_high - lowest_low + 1e-9)

        # ── Stochastic %K / %D ───────────────────────────────────────────────
        ll14 = lo.rolling(14).min()
        hh14 = h.rolling(14).max()
        df["stoch_k"] = 100 * (c - ll14) / (hh14 - ll14 + 1e-9)
        df["stoch_d"] = df["stoch_k"].rolling(3).mean()

        return df

    def _volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bollinger Bands, ATR, historical volatility."""
        c  = df["close"]
        h  = df["high"]
        lo = df["low"]

        # ── Bollinger Bands ──────────────────────────────────────────────────
        sma20 = c.rolling(20).mean()
        std20 = c.rolling(20).std()
        upper = sma20 + 2 * std20
        lower = sma20 - 2 * std20
        df["bb_upper"]    = upper
        df["bb_lower"]    = lower
        df["bb_width"]    = (upper - lower) / sma20          # band width
        df["bb_position"] = (c - lower) / (upper - lower + 1e-9)  # 0=bottom, 1=top

        # Price breaking out of upper band
        df["bb_breakout_up"]   = (c > upper).astype(int)
        df["bb_breakout_down"] = (c < lower).astype(int)

        # ── ATR (Average True Range) ─────────────────────────────────────────
        prev_c = c.shift(1)
        tr = pd.concat([
            h - lo,
            (h - prev_c).abs(),
            (lo - prev_c).abs()
        ], axis=1).max(axis=1)
        df["atr_14"]        = tr.ewm(com=13, adjust=False).mean()
        df["atr_pct"]       = df["atr_14"] / c          # normalised by price

        # ── Historical volatility (20-day rolling std of log returns) ────────
        log_ret = np.log(c / c.shift(1))
        df["hvol_20"] = log_ret.rolling(20).std() * np.sqrt(252)  # annualised

        # Volatility regime: is today's vol above its own 60-day average?
        df["vol_expansion"] = (
            df["hvol_20"] > df["hvol_20"].rolling(60, min_periods=5).mean()
        ).astype(int)

        return df

    def _volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volume ratios, OBV, volume momentum."""
        v = df["volume"].replace(0, np.nan)
        c = df["close"]

        # Volume relative to its own moving averages
        df["vol_ratio_5"]  = v / v.rolling(5).mean()
        df["vol_ratio_20"] = v / v.rolling(20).mean()

        # Volume spike: today's volume > 2× 20-day average
        df["vol_spike"] = (df["vol_ratio_20"] > 2.0).astype(int)

        # On-Balance Volume (OBV) — cumulative volume direction
        direction = np.sign(c.diff()).fillna(0)
        df["obv"] = (v * direction).cumsum()
        df["obv_sma20"] = df["obv"].rolling(20).mean()
        df["obv_vs_sma"] = (df["obv"] - df["obv_sma20"]) / df["obv_sma20"].abs()

        # Price-volume divergence: price up but volume down (weak rally)
        price_up  = (c.diff() > 0)
        vol_down  = (v.diff() < 0)
        df["pv_divergence"] = (price_up & vol_down).astype(int)

        # Turnover ratio (if available) — proxy for liquidity
        if "turnover" in df.columns:
            df["turnover_ratio"] = df["turnover"] / df["turnover"].rolling(20).mean()

        return df

    def _institutional_features(self, df: pd.DataFrame,
                                  inst: pd.DataFrame) -> pd.DataFrame:
        """
        三大法人 features — one of the strongest edges in Taiwan market.
        Foreign investors (外資) in particular have significant predictive power.
        """
        if inst.empty:
            # Fill with zeros if no institutional data available
            for col in ["foreign_net","trust_net","total_net",
                        "inst_momentum_5","inst_consecutive_buy",
                        "foreign_vs_avg","inst_net_pct"]:
                df[col] = 0.0
            return df

        # Merge on date
        df = df.merge(inst, on="date", how="left")

        # Fill missing institutional days (weekends already excluded, but gaps possible)
        for col in ["foreign_net","trust_net","dealer_net","total_net"]:
            if col in df.columns:
                df[col] = df[col].fillna(0)

        # 5-day rolling net flow momentum
        df["inst_momentum_5"]  = df["total_net"].rolling(5).sum()
        df["inst_momentum_10"] = df["total_net"].rolling(10).sum()

        # Foreign investor momentum specifically (strongest signal)
        df["foreign_momentum_5"] = df["foreign_net"].rolling(5).sum()

        # Consecutive buying streak (how many days in a row net positive?)
        streak = []
        count  = 0
        for val in df["total_net"]:
            count = count + 1 if val > 0 else 0
            streak.append(count)
        df["inst_consecutive_buy"] = streak

        # Foreign net vs its own 20-day average (normalised)
        f_avg = df["foreign_net"].rolling(20).mean()
        f_std = df["foreign_net"].rolling(20).std().replace(0, 1)
        df["foreign_vs_avg"] = (df["foreign_net"] - f_avg) / f_std

        # Institutional net as % of volume (relative significance)
        df["inst_net_pct"] = df["total_net"].abs() / (df["volume"].replace(0, np.nan) + 1e-9)

        return df

    def _label(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        3-class label for each trading day:
          2 = BUY  — best price in next 5 days rises ≥ +3%
          0 = SELL — worst price in next 5 days falls ≤ -3%
          1 = HOLD — neither condition met

        When both conditions could apply (volatile stock),
        BUY takes priority since we're looking for actionable signals.
        """
        c = df["close"]
        labels        = pd.Series(1, index=df.index, dtype=int)  # default HOLD
        forward_return = pd.Series(np.nan, index=df.index, dtype=float)

        for i in range(len(c) - LABEL_HORIZON):
            current_price = c.iloc[i]
            if current_price <= 0:
                continue

            future_slice = c.iloc[i+1 : i+1+LABEL_HORIZON]
            future_max   = future_slice.max()
            future_min   = future_slice.min()

            max_return = (future_max / current_price) - 1
            min_return = (future_min / current_price) - 1

            forward_return.iloc[i] = max_return  # store best-case return

            if max_return >= LABEL_BUY_THRESHOLD:
                labels.iloc[i] = 2   # BUY
            elif min_return <= -LABEL_SELL_THRESHOLD:
                labels.iloc[i] = 0   # SELL
            # else stays 1 = HOLD

        df["forward_return"] = forward_return
        df["label"]          = labels
        return df

    # ────────────────────────────────────────────────────────────────────────
    # Public API
    # ────────────────────────────────────────────────────────────────────────
    def build_latest(self, stock_id: str) -> pd.DataFrame:
        """
        產生用於即時預測的特徵（不計算label，不砍尾段）。
        與 build() 共用所有特徵計算邏輯，但保留最新一天的資料。
        """
        prices = self._load_prices(stock_id)
        if prices.empty or len(prices) < 80:
            return pd.DataFrame()

        inst = self._load_institutional(stock_id)

        df = prices.copy()
        df["stock_id"] = stock_id

        if hasattr(self, '_market_df') and not self._market_df.empty:
            df = df.merge(self._market_df, on='date', how='left')
            market_cols = [c for c in df.columns if c.startswith('twii_')]
            df[market_cols] = df[market_cols].ffill()

        fund_df = self._load_fundamentals(stock_id)
        if not fund_df.empty:
            df['date_dt'] = pd.to_datetime(df['date'])
            fund_cols = ['roe', 'gross_margin', 'op_margin', 'net_margin',
                         'asset_turnover', 'fin_leverage', 'rd_ratio',
                         'inv_turnover', 'roe_qoq_growth', 'gross_margin_trend',
                         'op_margin_trend', 'revenue_growth', 'fundamental_score']
            df = pd.merge_asof(
                df.sort_values('date_dt'),
                fund_df[['publish_date'] + fund_cols].sort_values('publish_date'),
                left_on='date_dt', right_on='publish_date', direction='backward'
            )
            df = df.drop(columns=['date_dt', 'publish_date'], errors='ignore')

        rev_df = self._load_monthly_revenue(stock_id)
        if not rev_df.empty:
            df['date_dt'] = pd.to_datetime(df['date'])
            rev_df = rev_df.rename(columns={'date': 'rev_date'})
            df = pd.merge_asof(
                df.sort_values('date_dt'), rev_df.sort_values('rev_date'),
                left_on='date_dt', right_on='rev_date', direction='backward'
            )
            df = df.drop(columns=['date_dt', 'rev_date'], errors='ignore')

        margin_df = self._load_margin(stock_id)
        if not margin_df.empty:
            df['date_dt'] = pd.to_datetime(df['date'])
            margin_df = margin_df.rename(columns={'date': 'margin_date'})
            df = pd.merge_asof(
                df.sort_values('date_dt'), margin_df.sort_values('margin_date'),
                left_on='date_dt', right_on='margin_date', direction='backward'
            )
            df = df.drop(columns=['date_dt', 'margin_date'], errors='ignore')

        ind_df = self._load_industry_strength(stock_id)
        if not ind_df.empty:
            df['date_dt'] = pd.to_datetime(df['date'])
            ind_df = ind_df.rename(columns={'date': 'ind_date'})
            df = pd.merge_asof(
                df.sort_values('date_dt'), ind_df.sort_values('ind_date'),
                left_on='date_dt', right_on='ind_date', direction='backward'
            )
            df = df.drop(columns=['date_dt', 'ind_date'], errors='ignore')

        if hasattr(self, '_futures_df') and not self._futures_df.empty:
            df['date_dt'] = pd.to_datetime(df['date'])
            fut_df = self._futures_df.rename(columns={'date': 'fut_date'})
            df = pd.merge_asof(
                df.sort_values('date_dt'), fut_df.sort_values('fut_date'),
                left_on='date_dt', right_on='fut_date', direction='backward'
            )
            df = df.drop(columns=['date_dt', 'fut_date'], errors='ignore')

        df = df.sort_values('date').reset_index(drop=True)

        df = self._trend_features(df)
        df = self._momentum_features(df)
        df = self._volatility_features(df)
        df = self._volume_features(df)
        df = self._institutional_features(df, inst)

        raw_cols = ["open", "high", "low", "sma_5", "sma_10", "sma_20", "sma_60",
                    "ema_12", "ema_26", "bb_upper", "bb_lower", "obv", "obv_sma20"]
        df = df.drop(columns=[c for c in raw_cols if c in df.columns])

        # 只取最新一天，不做dropna截斷整段歷史
        return df.tail(1)

    def build_all_latest(self) -> pd.DataFrame:
        """為所有股票產生最新一天的即時特徵，給predict_today使用。"""
        if not hasattr(self, '_market_df'):
            self._market_df = self._load_market_trend()
        if not hasattr(self, '_futures_df'):
            self._futures_df = self._load_futures()

        stock_ids = self._load_all_stock_ids()
        frames = []
        for sid in stock_ids:
            try:
                row = self.build_latest(sid)
                if not row.empty:
                    frames.append(row)
            except Exception as e:
                logger.error(f"{sid}: build_latest failed — {e}")

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def build(self, stock_id: str,
              start_date: str = None,
              end_date:   str = None) -> pd.DataFrame:
        """
        Build the full feature matrix for one stock.

        Returns a DataFrame with 80+ feature columns + label column,
        with NaN rows (from rolling windows) dropped.
        """
        logger.info(f"Building features: {stock_id}")

        prices = self._load_prices(stock_id)
        if prices.empty or len(prices) < 80:
            logger.warning(f"{stock_id}: not enough price rows ({len(prices)}), skipping")
            return pd.DataFrame()

        inst = self._load_institutional(stock_id)

        # Apply date filter if requested
        if start_date:
            prices = prices[prices["date"] >= start_date]
        if end_date:
            prices = prices[prices["date"] <= end_date]

        df = prices.copy()
        df["stock_id"] = stock_id

        # 合併大盤趨勢特徵
        if hasattr(self, '_market_df') and not self._market_df.empty:
            df = df.merge(self._market_df, on='date', how='left')
            market_cols = [c for c in df.columns if c.startswith('twii_')]
            df[market_cols] = df[market_cols].ffill()

        # 合併財報特徵
        fund_df = self._load_fundamentals(stock_id)
        if not fund_df.empty:
            df['date_dt'] = pd.to_datetime(df['date'])
            fund_cols = ['roe', 'gross_margin', 'op_margin', 'net_margin',
                         'asset_turnover', 'fin_leverage', 'rd_ratio',
                         'inv_turnover', 'roe_qoq_growth', 'gross_margin_trend',
                         'op_margin_trend', 'revenue_growth', 'fundamental_score']
            df = pd.merge_asof(
                df.sort_values('date_dt'),
                fund_df[['publish_date'] + fund_cols].sort_values('publish_date'),
                left_on='date_dt',
                right_on='publish_date',
                direction='backward'
            )
            df = df.drop(columns=['date_dt', 'publish_date'], errors='ignore')

        # 合併月營收特徵
        rev_df = self._load_monthly_revenue(stock_id)
        if not rev_df.empty:
            df['date_dt'] = pd.to_datetime(df['date'])
            rev_df = rev_df.rename(columns={'date': 'rev_date'})
            df = pd.merge_asof(
                df.sort_values('date_dt'),
                rev_df.sort_values('rev_date'),
                left_on='date_dt',
                right_on='rev_date',
                direction='backward'
            )
            df = df.drop(columns=['date_dt', 'rev_date'], errors='ignore')

        # 合併融資融券特徵
        margin_df = self._load_margin(stock_id)
        if not margin_df.empty:
            df['date_dt'] = pd.to_datetime(df['date'])
            margin_df = margin_df.rename(columns={'date': 'margin_date'})
            df = pd.merge_asof(
                df.sort_values('date_dt'),
                margin_df.sort_values('margin_date'),
                left_on='date_dt',
                right_on='margin_date',
                direction='backward'
            )
            df = df.drop(columns=['date_dt', 'margin_date'], errors='ignore')

        # 合併產業相對強度
        ind_df = self._load_industry_strength(stock_id)
        if not ind_df.empty:
            df['date_dt'] = pd.to_datetime(df['date'])
            ind_df = ind_df.rename(columns={'date': 'ind_date'})
            df = pd.merge_asof(
                df.sort_values('date_dt'),
                ind_df.sort_values('ind_date'),
                left_on='date_dt',
                right_on='ind_date',
                direction='backward'
            )
            df = df.drop(columns=['date_dt', 'ind_date'], errors='ignore')

        # 合併外資期貨淨部位
        if hasattr(self, '_futures_df') and not self._futures_df.empty:
            df['date_dt'] = pd.to_datetime(df['date'])
            fut_df = self._futures_df.rename(columns={'date': 'fut_date'})
            df = pd.merge_asof(
                df.sort_values('date_dt'),
                fut_df.sort_values('fut_date'),
                left_on='date_dt',
                right_on='fut_date',
                direction='backward'
            )
            df = df.drop(columns=['date_dt', 'fut_date'], errors='ignore')

        df = df.sort_values('date').reset_index(drop=True)

        # Build each feature group
        df = self._trend_features(df)
        df = self._momentum_features(df)
        df = self._volatility_features(df)
        df = self._volume_features(df)
        df = self._institutional_features(df, inst)
        df = self._label(df)

        # Drop raw price columns — model shouldn't see raw close directly
        # (it sees it implicitly through all the derived features)
        raw_cols = ["open","high","low","sma_5","sma_10","sma_20","sma_60",
                    "ema_12","ema_26","bb_upper","bb_lower","obv","obv_sma20"]
        df = df.drop(columns=[c for c in raw_cols if c in df.columns])

        # Drop the last LABEL_HORIZON rows (no label available yet — future unknown)
        df = df.iloc[:-LABEL_HORIZON]

        # Drop rows where any feature is NaN (from rolling windows at start)
        n_before = len(df)
        # Debug: show which columns still have NaNs
        nan_counts = df.isnull().sum()
        problem_cols = nan_counts[nan_counts > len(df) * 0.5]
        if not problem_cols.empty:
            logger.debug(f"Columns with >50% NaN: {problem_cols.to_dict()}")
        df = df.dropna(subset=["rsi_14", "macd_hist", "bb_position", "atr_pct", "vol_ratio_20", "sma5_vs_sma20", "close"])
        n_after  = len(df)
        logger.info(f"{stock_id}: {n_after} clean rows ({n_before - n_after} dropped for NaN)")

        return df.reset_index(drop=True)

    def build_all(self, limit: int = None,
                  start_date: str = None,
                  end_date:   str = None) -> pd.DataFrame:
        """
        Build features for every stock in the database and concatenate.
        This is the dataset you'll feed directly into XGBoost.

        Args:
            limit      : cap number of stocks (useful for testing)
            start_date : only include rows on/after this date
            end_date   : only include rows on/before this date
        """
        # 預先載入大盤資料（只載入一次）
        logger.info("載入大盤趨勢資料...")
        self._market_df = self._load_market_trend()
        if not self._market_df.empty:
            logger.info(f"大盤資料：{len(self._market_df)} 天")
        else:
            logger.warning("大盤資料載入失敗")
            # 預先載入期貨法人資料（只載入一次，所有股票共用）
            logger.info("載入期貨法人資料...")
            self._futures_df = self._load_futures()
            if not self._futures_df.empty:
                logger.info(f"期貨法人資料：{len(self._futures_df)} 天")
            else:
                logger.warning("期貨法人資料載入失敗")
        # 預先載入期貨法人資料（只載入一次）
        logger.info("載入期貨法人資料...")
        self._futures_df = self._load_futures()
        if not self._futures_df.empty:
            logger.info(f"期貨法人資料：{len(self._futures_df)} 天")
        else:
            logger.warning("期貨法人資料載入失敗")

        stock_ids = self._load_all_stock_ids()
        if limit:
            stock_ids = stock_ids[:limit]

        logger.info(f"Building features for {len(stock_ids)} stocks…")
        frames = []

        for i, sid in enumerate(stock_ids, 1):
            try:
                df = self.build(sid, start_date, end_date)
                if not df.empty:
                    frames.append(df)
                    if i % 50 == 0:
                        logger.info(f"  {i}/{len(stock_ids)} done — {sum(len(f) for f in frames):,} rows so far")
            except Exception as e:
                logger.error(f"{sid}: feature build failed — {e}")

        if not frames:
            logger.error("No features built — check your database has data")
            return pd.DataFrame()

        combined = pd.concat(frames, ignore_index=True)
        logger.info(f"Done — {len(combined):,} total rows, {len(combined.columns)} columns")
        logger.info(f"Label balance: {combined['label'].mean():.1%} positive (buy signals)")
        return combined

    def feature_names(self) -> list[str]:
        """Return the list of feature column names (excludes meta + label columns)."""
        exclude = {"date", "stock_id", "close", "volume", "change_pct",
                   "turnover", "forward_return", "label"}
        # Build a tiny sample to get the columns
        sample = self._load_all_stock_ids()
        if not sample:
            return []
        df = self.build(sample[0])
        return [c for c in df.columns if c not in exclude]

    def save(self, df: pd.DataFrame, path: str = "data/features.parquet"):
        """Save the feature matrix to parquet — fast to reload for model training."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        logger.info(f"Saved {len(df):,} rows → {out}  ({out.stat().st_size / 1e6:.1f} MB)")

    def load(self, path: str = "data/features.parquet") -> pd.DataFrame:
        """Load a previously saved feature matrix."""
        return pd.read_parquet(path)

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
    fe = FeatureEngineer()
    df = fe.build_all()
    if not df.empty:
            fe.save(df)
            print(f"\n✓ Done — {len(df):,} rows × {len(df.columns)} columns")
            print(f"  Saved to data/features.parquet")
            counts = df['label'].value_counts().sort_index()
            total = len(df)
            print(f"  SELL (0): {counts.get(0, 0):>6,}  ({counts.get(0, 0) / total:.1%})")
            print(f"  HOLD (1): {counts.get(1, 0):>6,}  ({counts.get(1, 0) / total:.1%})")
            print(f"  BUY  (2): {counts.get(2, 0):>6,}  ({counts.get(2, 0) / total:.1%})")
    else:
            print("No features built — check logs above for errors")
