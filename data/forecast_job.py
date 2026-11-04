"""
Forecast job: builds the `forecast_summary` table.

In production this runs every hour after inventory refreshes.
The AI never scans the big `sales` table at question time -- the
stock tool only reads this small, pre-computed summary.

Run on its own:  python data/forecast_job.py
"""
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb

DB_PATH = Path(__file__).resolve().parent / "store.duckdb"
HISTORY_DAYS = 28  # look back 4 weeks to learn weekday vs weekend sales rates


def days_until_monday(today: date) -> list[date]:
    """All days from today up to and including Sunday."""
    days = [today]
    while days[-1].weekday() != 6:  # 6 = Sunday
        days.append(days[-1] + timedelta(days=1))
    return days


def build_forecast_summary(con: duckdb.DuckDBPyConnection, today: date | None = None) -> int:
    today = today or date.today()
    horizon = days_until_monday(today)

    rows = con.execute(
        """
        WITH hist AS (
            SELECT store_id, product_id,
                   AVG(CASE WHEN dayofweek(sale_date) NOT IN (0, 6) THEN units_sold END) AS weekday_rate,
                   AVG(CASE WHEN dayofweek(sale_date) IN (0, 6)     THEN units_sold END) AS weekend_rate,
                   AVG(units_sold) AS avg_rate
            FROM sales
            WHERE sale_date >= ?::DATE - ?::INTEGER
            GROUP BY store_id, product_id
        )
        SELECT i.store_id, i.product_id, i.on_hand,
               COALESCE(h.weekday_rate, 0), COALESCE(h.weekend_rate, 0), COALESCE(h.avg_rate, 0)
        FROM inventory i
        LEFT JOIN hist h USING (store_id, product_id)
        """,
        [today, HISTORY_DAYS],
    ).fetchall()

    computed_at = datetime.now().replace(microsecond=0)
    out = []
    for store_id, product_id, on_hand, wd_rate, we_rate, avg_rate in rows:
        # Walk forward day by day until Sunday and see when stock hits zero.
        remaining = float(on_hand)
        demand = 0.0
        stockout_date = None
        for d in horizon:
            need = we_rate if d.weekday() >= 5 else wd_rate
            demand += need
            remaining -= need
            if remaining <= 0 and stockout_date is None:
                stockout_date = d
        days_of_cover = round(on_hand / avg_rate, 1) if avg_rate > 0 else None
        out.append((
            store_id, product_id, on_hand,
            round(wd_rate, 1), round(we_rate, 1), days_of_cover,
            round(demand, 1), stockout_date, stockout_date is not None, computed_at,
        ))

    con.execute("""
        CREATE OR REPLACE TABLE forecast_summary (
            store_id              INTEGER,
            product_id            VARCHAR,
            on_hand               INTEGER,
            weekday_rate          DOUBLE,   -- avg units/day Mon-Fri
            weekend_rate          DOUBLE,   -- avg units/day Sat-Sun
            days_of_cover         DOUBLE,   -- on_hand / avg daily sales
            demand_until_monday   DOUBLE,   -- expected units sold from today to end of Sunday
            est_stockout_date     DATE,     -- NULL if it lasts past Sunday
            runs_out_this_weekend BOOLEAN,
            computed_at           TIMESTAMP
        )
    """)
    con.executemany("INSERT INTO forecast_summary VALUES (?,?,?,?,?,?,?,?,?,?)", out)
    return len(out)


if __name__ == "__main__":
    with duckdb.connect(str(DB_PATH)) as con:
        n = build_forecast_summary(con)
    print(f"forecast_summary rebuilt: {n} rows")
