"""
database.py — SQLite storage layer for Taiwan swing trading pipeline.

Tables:
  stock_prices     — daily OHLCV for every stock
  stock_info       — stock metadata (name, industry, market)
  institutional    — 三大法人 (foreign/trust/dealer) buy/sell flows
  pipeline_log     — tracks each fetch run for auditing & resumability
"""

import sqlite3
import logging
from pathlib import Path
from contextlib import contextmanager

DB_PATH = Path(__file__).parent / "data" / "taiwan_stocks.db"
logger = logging.getLogger(__name__)


@contextmanager
def get_connection():
    """Context manager — always commits or rolls back cleanly."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # access columns by name
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_database():
    """Create all tables if they don't already exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with get_connection() as conn:
        conn.executescript("""
            -- Daily price + volume data (OHLCV)
            CREATE TABLE IF NOT EXISTS stock_prices (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                stock_id      TEXT    NOT NULL,
                date          TEXT    NOT NULL,
                open          REAL,
                high          REAL,
                low           REAL,
                close         REAL,
                volume        INTEGER,
                change_pct    REAL,
                turnover      REAL,
                UNIQUE(stock_id, date)
            );
            CREATE INDEX IF NOT EXISTS idx_prices_stock_date
                ON stock_prices(stock_id, date);

            -- Stock metadata
            CREATE TABLE IF NOT EXISTS stock_info (
                stock_id          TEXT PRIMARY KEY,
                name              TEXT,
                industry_category TEXT,
                market_type       TEXT,   -- 'twse' or 'tpex'
                listed_date       TEXT,
                updated_at        TEXT DEFAULT (datetime('now'))
            );

            -- 三大法人: institutional investor buy/sell flows
            CREATE TABLE IF NOT EXISTS institutional (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                stock_id        TEXT    NOT NULL,
                date            TEXT    NOT NULL,
                foreign_buy     INTEGER DEFAULT 0,
                foreign_sell    INTEGER DEFAULT 0,
                foreign_net     INTEGER DEFAULT 0,
                trust_buy       INTEGER DEFAULT 0,
                trust_sell      INTEGER DEFAULT 0,
                trust_net       INTEGER DEFAULT 0,
                dealer_buy      INTEGER DEFAULT 0,
                dealer_sell     INTEGER DEFAULT 0,
                dealer_net      INTEGER DEFAULT 0,
                total_net       INTEGER DEFAULT 0,
                UNIQUE(stock_id, date)
            );
            CREATE INDEX IF NOT EXISTS idx_inst_stock_date
                ON institutional(stock_id, date);

            -- Pipeline audit log
            CREATE TABLE IF NOT EXISTS pipeline_log (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                run_at      TEXT DEFAULT (datetime('now')),
                data_type   TEXT NOT NULL,
                start_date  TEXT,
                end_date    TEXT,
                rows_saved  INTEGER DEFAULT 0,
                status      TEXT DEFAULT 'ok',
                message     TEXT
            );
        """)

    logger.info(f"Database ready at {DB_PATH}")


def log_run(data_type: str, start_date: str, end_date: str,
            rows_saved: int, status: str = "ok", message: str = ""):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO pipeline_log
                (data_type, start_date, end_date, rows_saved, status, message)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (data_type, start_date, end_date, rows_saved, status, message))


def get_latest_date(stock_id: str, table: str = "stock_prices") -> str | None:
    """Return the most recent date stored for a given stock — used for incremental updates."""
    with get_connection() as conn:
        row = conn.execute(
            f"SELECT MAX(date) as d FROM {table} WHERE stock_id = ?",
            (stock_id,)
        ).fetchone()
        return row["d"] if row else None
