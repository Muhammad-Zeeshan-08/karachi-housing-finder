# Karachi Housing Finder (Assignment 2)

A data-cleaning pipeline, SQL queries, a "closest home" matcher and a Streamlit
app with honest charts, built on a messy Karachi property-portal export.

## What was built

| Task | Where | What it does |
|------|-------|--------------|
| 1. ETL | `housing_service.run_housing_etl` | Removes duplicate `listing_id`s, normalises neighbourhood names (`.str.strip().str.lower().map(AREA_MAP)`), attaches `area_id`, drops prices `<= 0` and IQR outliers, **keeps** rows with blank `year_built`, writes `data/cleaned/karachi_housing.db` (`if_exists="replace"`) and `data/cleaned/quality_report.json`. |
| 2. SQL | `query_all_listings`, `query_area_summary`, `query_empty_areas` | `INNER JOIN`; `GROUP BY` + parameterised `HAVING COUNT(l.listing_id) >= ?`; `LEFT JOIN ... WHERE l.listing_id IS NULL` (returns Bahria Town). |
| 3. Matcher | `find_similar_homes` | Min-max scales bedrooms / sqft / price, scales the buyer's target with the same min and span, Euclidean distance, converts to a 0-100 % `match_pct`, returns top N. |
| 4. Charts | `app.py` view 3 | Median price by neighbourhood, median price by bedrooms (both y-axis from 0 with value labels), sq ft vs price scatter (legend "Neighborhood"). Every chart has a "How to read" box. |
| Stretch | `add_price_per_sqft` | `price_crore * 10_000_000 / sqft`, shown in the matcher and audit tables. |

`data/raw/` is never modified (a test checks the SHA-256 of both CSVs).

## ETL result (see `data/cleaned/quality_report.json`)

| Metric | Value |
|---|---|
| Raw listings | 23 |
| Duplicates removed (H101) | 1 |
| Negative prices dropped (-2.5 Cr) | 1 |
| Outliers dropped (999 Cr; limit = Q3 + 1.5*IQR = 11.15 Cr) | 1 |
| Blank `year_built` rows kept | 4 |
| Clean listings | 20 |

## Run it

From the folder that contains this README:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -v tests/test_housing.py    # the 3 official tests
pytest -v                          # + extra edge-case tests (15 total)
streamlit run app.py
```

From the course repo root the commands in the brief also work:

```bash
pytest -v week2/day2/04_takehome_karachi_housing/tests/test_housing.py
streamlit run week2/day2/04_takehome_karachi_housing/app.py
```

## Design decisions

- **No silent data loss.** There is no blind `dropna()`. Rows with an unknown
  neighbourhood would be dropped explicitly and counted in
  `unmapped_area_rows_dropped` (0 for this data).
- **Idempotent.** Tables are replaced and the report has no timestamps, so
  re-running gives identical output (tested).
- **Safe SQL.** The `HAVING` threshold is a bound `?` parameter, never an f-string.
  Connections are always closed.
- **Euclidean, not cosine.** Cosine ignores size, so a 2-bed flat and a 4-bed
  house with proportional specs would look identical.
- **Honest charts.** Bars start at 0, values are labelled, axes are titled and
  each chart explains itself in plain English.
- **Inputs are never mutated** (the ETL and the matcher work on copies).

## Known limitations

- Min-max scaling uses the listings passed in, so with an area filter the scale
  is that area's own range.
- The three match features are weighted equally.
- Only 20 homes, so medians per bedroom count rest on few rows.

## Files

```
app.py  housing_service.py  requirements.txt  README.md  .gitignore
data/raw/        untouched input CSVs
data/cleaned/    generated DB + quality_report.json
tests/           test_housing.py (official) + test_extra_edge_cases.py
```
