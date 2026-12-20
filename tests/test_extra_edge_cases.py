"""Extra safety-net tests (the official 3 tests live in test_housing.py)."""

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

from housing_service import (  # noqa: E402
    add_price_per_sqft,
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

RAW_DIR = APP_DIR / "data" / "raw"

# SHA-256 of the ORIGINAL starter files: proves data/raw/ was never edited.
RAW_HASHES = {
    "areas.csv": "d9219383c2c9047545a37785c5ca78986b538980d4f21a83d619beae2e0ff5c4",
    "listings_raw.csv": "63406d609d62367bc18ce9a0f72f8a2d40499ca9f4c2932f019248a33fd6b6f3",
}


@pytest.fixture()
def etl(tmp_path):
    areas = pd.read_csv(RAW_DIR / "areas.csv")
    raw = pd.read_csv(RAW_DIR / "listings_raw.csv")
    db = tmp_path / "karachi_housing.db"
    clean, report = run_housing_etl(areas, raw, db)
    return areas, raw, db, clean, report


def test_raw_files_are_untouched(etl):
    for name, expected in RAW_HASHES.items():
        assert hashlib.sha256((RAW_DIR / name).read_bytes()).hexdigest() == expected


def test_etl_does_not_mutate_inputs(etl):
    areas, raw, *_ = etl
    assert list(raw.columns) == list(pd.read_csv(RAW_DIR / "listings_raw.csv").columns)
    assert len(raw) == 23 and "area_name" not in raw.columns


def test_clean_data_quality(etl):
    _, _, _, clean, report = etl
    assert clean["listing_id"].is_unique
    assert (clean["price_crore"] > 0).all() and clean["price_crore"].max() < 20
    assert clean["area_id"].notna().all()
    assert set(clean["area_name"]) == {
        "DHA Phase 6", "Clifton", "PECHS", "Gulshan-e-Iqbal", "North Nazimabad"
    }
    assert clean["year_built"].isna().sum() == 4
    assert report["clean_listings"] == 20
    assert report["unmapped_area_rows_dropped"] == 0


def test_quality_report_json_matches_return_value(etl):
    _, _, db, _, report = etl
    assert json.loads((db.parent / "quality_report.json").read_text()) == report


def test_db_tables_not_duplicated_after_rerun(etl):
    areas, raw, db, *_ = etl
    run_housing_etl(areas, raw, db)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0] == 20
        assert conn.execute("SELECT COUNT(*) FROM areas").fetchone()[0] == 6
    conn.close()


def test_unknown_area_is_dropped_and_reported(tmp_path):
    areas = pd.read_csv(RAW_DIR / "areas.csv")
    raw = pd.read_csv(RAW_DIR / "listings_raw.csv")
    extra = raw.iloc[[0]].copy()
    extra["listing_id"], extra["area_raw"] = "H999", "Mars Colony"
    clean, report = run_housing_etl(areas, pd.concat([raw, extra]), tmp_path / "x.db")
    assert report["unmapped_area_rows_dropped"] == 1
    assert "H999" not in set(clean["listing_id"])


def test_area_summary_having_threshold(etl):
    _, _, db, *_ = etl
    assert len(query_area_summary(db, 1)) == 5
    assert len(query_area_summary(db, 5)) == 0
    assert set(query_area_summary(db, 1).columns) >= {"listing_count", "avg_price_crore"}


def test_empty_areas_only_bahria(etl):
    _, _, db, *_ = etl
    assert query_empty_areas(db)["area_name"].tolist() == ["Bahria Town"]


def test_matcher_exact_home_is_100_percent(etl):
    _, _, db, *_ = etl
    homes = query_all_listings(db)
    best = find_similar_homes(homes, 3, 1800, 3.6, top_n=1).iloc[0]  # = H109
    assert best["listing_id"] == "H109" and best["match_pct"] == 100.0


def test_matcher_sorted_bounded_and_non_mutating(etl):
    _, _, db, *_ = etl
    homes = query_all_listings(db)
    cols_before = list(homes.columns)
    res = find_similar_homes(homes, 5, 4500, 12.0, top_n=10)
    assert res["match_pct"].is_monotonic_decreasing
    assert res["match_pct"].between(0, 100).all()
    assert list(homes.columns) == cols_before


def test_matcher_edge_cases(etl):
    _, _, db, *_ = etl
    homes = query_all_listings(db)
    assert len(find_similar_homes(homes.head(1), 3, 1800, 3.8)) == 1  # zero span
    assert find_similar_homes(homes.iloc[0:0], 3, 1800, 3.8).empty
    with pytest.raises(ValueError):
        find_similar_homes(homes.drop(columns=["sqft"]), 3, 1800, 3.8)


def test_price_per_sqft_formula():
    df = pd.DataFrame({"price_crore": [3.9], "sqft": [1750]})
    assert add_price_per_sqft(df)["price_per_sqft"].iloc[0] == round(3.9 * 1e7 / 1750)
