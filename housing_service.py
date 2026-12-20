"""
Karachi Housing Finder - service layer (pandas + NumPy + SQLite)
================================================================

Contains everything that is NOT user interface:

  Task 1  run_housing_etl        - clean raw listings and load them into SQLite
  Task 2  query_all_listings     - INNER JOIN listings + areas
          query_area_summary     - INNER JOIN + GROUP BY + parameterised HAVING
          query_empty_areas      - LEFT JOIN ... WHERE l.listing_id IS NULL
  Task 3  find_similar_homes     - min-max scaling + Euclidean distance matcher
  Stretch add_price_per_sqft     - PKR per square foot column

Verify with:
    pytest -v week2/day2/04_takehome_karachi_housing/tests/test_housing.py
"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

# Maps a cleaned (stripped + lower-cased) raw neighbourhood string to the
# official area_name used in areas.csv.
AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}

# The three numeric features used by the "closest home" matcher.
MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]

# Columns kept in the cleaned `listings` table (order matters).
LISTING_COLS = [
    "listing_id", "title", "area_id", "area_name",
    "bedrooms", "baths", "sqft", "price_crore", "year_built",
]

CRORE = 10_000_000  # 1 Crore = 10,000,000 PKR


# --------------------------------------------------------------------------- #
# Stretch: price per square foot
# --------------------------------------------------------------------------- #
def add_price_per_sqft(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with a `price_per_sqft` column (PKR per sq ft).

    Formula: price_crore * 10_000_000 / sqft, rounded to whole rupees.
    """
    out = df.copy()
    out["price_per_sqft"] = (out["price_crore"] * CRORE / out["sqft"]).round(0)
    return out


# --------------------------------------------------------------------------- #
# Task 1: ETL
# --------------------------------------------------------------------------- #
def run_housing_etl(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
    db_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """Clean the raw listings, load SQLite and write quality_report.json.

    The pipeline is repeatable (idempotent): tables are replaced, never
    appended, and the report contains no timestamps, so running it twice on
    the same input gives identical results.

    Inputs are never modified; the raw CSV files in data/raw/ stay untouched.

    Returns
    -------
    (clean_df, report)
        clean_df : cleaned listings (20 rows for the supplied data)
        report   : dictionary of data-quality counters (also saved as JSON)
    """
    db_path = Path(db_path)
    clean = raw_listings_df.copy()  # never mutate the caller's DataFrame
    report: dict = {"raw_listings": int(len(clean))}

    # 1. Remove duplicate listing_id rows (keep the first occurrence).
    clean["listing_id"] = clean["listing_id"].astype(str).str.strip()
    before = len(clean)
    clean = clean.drop_duplicates(subset=["listing_id"], keep="first")
    report["duplicates_removed"] = int(before - len(clean))

    # 2. Standardise neighbourhood names, then attach area_id.
    clean["area_name"] = (
        clean["area_raw"].astype(str).str.strip().str.lower().map(AREA_MAP)
    )
    area_lookup = dict(zip(areas_df["area_name"], areas_df["area_id"]))
    clean["area_id"] = clean["area_name"].map(area_lookup)

    # Rows whose neighbourhood is unknown can never be joined to `areas`.
    # Drop them explicitly and count them, instead of losing them silently.
    unmapped = clean["area_id"].isna()
    report["unmapped_area_rows_dropped"] = int(unmapped.sum())
    clean = clean[~unmapped]

    # 3a. Impossible prices (zero or negative).
    before = len(clean)
    clean = clean[clean["price_crore"] > 0]
    report["negative_prices_dropped"] = int(before - len(clean))

    # 3b. Extreme outliers above Q3 + 1.5 * IQR (e.g. the 999 Cr typo).
    q1 = clean["price_crore"].quantile(0.25)
    q3 = clean["price_crore"].quantile(0.75)
    upper_limit = q3 + 1.5 * (q3 - q1)
    before = len(clean)
    clean = clean[clean["price_crore"] <= upper_limit]
    report["outlier_prices_dropped"] = int(before - len(clean))
    report["price_upper_limit_crore"] = round(float(upper_limit), 4)

    # 4. year_built is optional: keep blank rows (NO blind dropna()).
    clean = clean[LISTING_COLS].copy()
    clean["year_built"] = clean["year_built"].astype("Int64")  # blanks -> <NA>
    report["missing_year_built_kept"] = int(clean["year_built"].isna().sum())

    clean = clean.sort_values("listing_id").reset_index(drop=True)
    report["clean_listings"] = int(len(clean))

    # 5. Save to SQLite + write the quality report.
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        areas_df.to_sql("areas", conn, if_exists="replace", index=False)
        clean.to_sql("listings", conn, if_exists="replace", index=False)
        conn.commit()

    with open(db_path.parent / "quality_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return clean, report


# --------------------------------------------------------------------------- #
# Task 2: SQLite joins
# --------------------------------------------------------------------------- #
def _read_sql(db_path: Path, sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run a read-only query and always close the connection."""
    with closing(sqlite3.connect(Path(db_path))) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def query_all_listings(db_path: Path) -> pd.DataFrame:
    """Task 2a: all clean listings with their neighbourhood `zone` (INNER JOIN)."""
    sql = """
        SELECT l.listing_id, l.title, a.area_name, a.zone,
               l.bedrooms, l.baths, l.sqft, l.price_crore, l.year_built
        FROM listings AS l
        INNER JOIN areas AS a ON l.area_id = a.area_id
        ORDER BY l.listing_id ASC
    """
    return _read_sql(db_path, sql)


def query_area_summary(db_path: Path, min_listings: int = 1) -> pd.DataFrame:
    """Task 2b: per-area listing count / average price / average size.

    Only areas with at least `min_listings` listings are returned.
    The threshold is passed as a bound parameter (never an f-string).
    """
    sql = """
        SELECT a.area_name, a.zone,
               COUNT(l.listing_id)         AS listing_count,
               ROUND(AVG(l.price_crore), 2) AS avg_price_crore,
               ROUND(AVG(l.sqft), 0)        AS avg_sqft
        FROM listings AS l
        INNER JOIN areas AS a ON l.area_id = a.area_id
        GROUP BY a.area_name, a.zone
        HAVING COUNT(l.listing_id) >= ?
        ORDER BY avg_price_crore DESC
    """
    return _read_sql(db_path, sql, params=(int(min_listings),))


def query_empty_areas(db_path: Path) -> pd.DataFrame:
    """Task 2c: neighbourhoods that have zero listings (LEFT JOIN + IS NULL)."""
    sql = """
        SELECT a.area_id, a.area_name, a.zone
        FROM areas AS a
        LEFT JOIN listings AS l ON a.area_id = l.area_id
        WHERE l.listing_id IS NULL
        ORDER BY a.area_name
    """
    return _read_sql(db_path, sql)


# --------------------------------------------------------------------------- #
# Task 3: closest-home matcher
# --------------------------------------------------------------------------- #
def find_similar_homes(
    listings_df: pd.DataFrame,
    target_bedrooms: int,
    target_sqft: int,
    target_price_crore: float,
    top_n: int = 5,
) -> pd.DataFrame:
    """Rank homes by closeness to the buyer's (bedrooms, sqft, budget).

    Steps
    -----
    1. Min-max scale each feature to 0..1 so that big numbers (sqft ~ 1800)
       do not drown out small ones (bedrooms ~ 3).
    2. Scale the buyer's target with the SAME column min and span.
    3. Euclidean distance between every home and the target.
    4. Convert distance to a 0-100 % `match_pct`
       (100 % = identical, 0 % = as far apart as the scaled space allows).

    Returns the `top_n` best homes, best first, with `match_pct` and
    `price_per_sqft` columns added.  The input DataFrame is not modified.
    """
    missing = [c for c in MATCH_FEATURE_COLS if c not in listings_df.columns]
    if missing:
        raise ValueError(f"listings_df is missing required columns: {missing}")

    # Only rows lacking a matching feature are skipped (year_built is not used).
    candidates = listings_df.dropna(subset=MATCH_FEATURE_COLS).copy()
    if candidates.empty:
        candidates["match_pct"] = pd.Series(dtype="float64")
        candidates["price_per_sqft"] = pd.Series(dtype="float64")
        return candidates

    raw_matrix = candidates[MATCH_FEATURE_COLS].to_numpy(dtype=np.float64)
    col_min = raw_matrix.min(axis=0)
    col_max = raw_matrix.max(axis=0)
    span = col_max - col_min
    safe_span = np.where(span == 0, 1.0, span)  # avoid divide-by-zero

    norm_matrix = (raw_matrix - col_min) / safe_span
    target_raw = np.array(
        [float(target_bedrooms), float(target_sqft), float(target_price_crore)]
    )
    target_norm = (target_raw - col_min) / safe_span

    distances = np.linalg.norm(norm_matrix - target_norm, axis=1)
    max_dist = float(np.sqrt(len(MATCH_FEATURE_COLS)))  # diagonal of unit cube
    candidates["match_pct"] = np.round(
        np.clip(1.0 - distances / max_dist, 0.0, 1.0) * 100, 1
    )

    ranked = candidates.sort_values(
        ["match_pct", "listing_id"], ascending=[False, True], kind="stable"
    )
    return add_price_per_sqft(ranked.head(int(top_n))).reset_index(drop=True)
