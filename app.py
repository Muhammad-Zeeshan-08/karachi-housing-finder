"""
Karachi Housing Finder (Streamlit UI)
=====================================
Run:  streamlit run week2/day2/04_takehome_karachi_housing/app.py

Views
  1. Find Similar Homes  - pick Bedrooms / Sq Ft / Budget, get the closest homes
  2. Neighborhood SQL Explorer - JOIN + HAVING + empty neighbourhoods
  3. Honest EDA Charts   - 3 charts, each with a plain-English "How to read"
  4. Raw vs Clean ETL Audit
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from housing_service import (
    add_price_per_sqft,
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "cleaned" / "karachi_housing.db"

st.set_page_config(page_title="Karachi Housing Finder", layout="wide")


def show_table(df: pd.DataFrame) -> None:
    """Full-width, index-free table (works on old and new Streamlit versions)."""
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:  # older Streamlit without width="stretch"
        st.dataframe(df, use_container_width=True, hide_index=True)


@st.cache_data
def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the untouched raw CSVs (read-only)."""
    return (
        pd.read_csv(RAW_DIR / "areas.csv"),
        pd.read_csv(RAW_DIR / "listings_raw.csv"),
    )


areas_raw_df, listings_raw_df = load_raw()

st.title("Karachi Housing Finder")
st.caption(
    "Cleans 23 messy Karachi property listings into SQLite (20 clean homes), "
    "matches homes to your Bedrooms + Sq Ft + Budget, and shows honest charts."
)

# --- Step 1: run the ETL once per session (or whenever the DB is missing) ----
if "housing_report" not in st.session_state or not DB_PATH.exists():
    _, first_report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
    st.session_state["housing_report"] = first_report
report = st.session_state["housing_report"]
listings_df = query_all_listings(DB_PATH)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Raw Listings", report["raw_listings"])
c2.metric("Duplicates Removed", report["duplicates_removed"])
c3.metric(
    "Bad / Outlier Prices Dropped",
    report["negative_prices_dropped"] + report["outlier_prices_dropped"],
)
c4.metric("Clean Karachi Homes", report["clean_listings"])

st.divider()

VIEWS = [
    "1. Find Similar Homes (Matcher)",
    "2. Neighborhood SQL Explorer",
    "3. Honest EDA Charts",
    "4. Raw vs Clean ETL Audit",
]
active_view = st.radio("Select View:", VIEWS, horizontal=True, key="housing_view")

# ----------------------------------------------------------------------------
# View 1: matcher
# ----------------------------------------------------------------------------
if active_view == VIEWS[0]:
    st.subheader("Pick Your Ideal Home Specs")
    a, b, c, d = st.columns(4)
    with a:
        target_bedrooms = st.radio("Bedrooms", [2, 3, 4, 5], index=1, horizontal=True)
    with b:
        target_sqft = st.slider("Area (Sq Ft)", 900, 4500, 1800, step=100)
    with c:
        target_price = st.slider("Target Budget (PKR Crore)", 1.0, 12.0, 3.8, step=0.2)
    with d:
        area_options = ["All Areas"] + sorted(listings_df["area_name"].unique())
        selected_area = st.selectbox("Area Filter (optional)", area_options)

    candidates = (
        listings_df
        if selected_area == "All Areas"
        else listings_df[listings_df["area_name"] == selected_area]
    )
    matches_df = find_similar_homes(
        candidates, target_bedrooms, target_sqft, target_price, top_n=5
    )
    show_table(
        matches_df[
            ["listing_id", "title", "area_name", "bedrooms", "sqft",
             "price_crore", "price_per_sqft", "match_pct"]
        ].rename(columns={"price_per_sqft": "price_per_sqft (PKR)", "match_pct": "match_%"})
    )
    st.caption(
        "How to read: 'match_%' is 100 when a home equals your wish on all three "
        "specs; higher is closer. Price per sq ft is in PKR."
    )

# ----------------------------------------------------------------------------
# View 2: SQL explorer
# ----------------------------------------------------------------------------
elif active_view == VIEWS[1]:
    st.subheader("SQLite Joins & HAVING")
    min_listings = st.radio(
        "Minimum listings per neighborhood (HAVING COUNT(*) >= ?)",
        [1, 3, 4], index=0, horizontal=True,
    )
    st.markdown("**Active neighborhoods (INNER JOIN + GROUP BY + HAVING):**")
    show_table(query_area_summary(DB_PATH, min_listings=min_listings))
    st.markdown("**Neighborhoods with ZERO listings (LEFT JOIN + IS NULL):**")
    show_table(query_empty_areas(DB_PATH))

# ----------------------------------------------------------------------------
# View 3: honest charts
# ----------------------------------------------------------------------------
elif active_view == VIEWS[2]:
    st.subheader("Karachi Housing Market Charts")
    sns.set_theme(style="whitegrid")

    # --- Chart 1: median price by neighbourhood --------------------------------
    median_by_area = (
        listings_df.groupby("area_name", as_index=False)["price_crore"]
        .median()
        .sort_values("price_crore", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=median_by_area, x="area_name", y="price_crore",
                hue="area_name", legend=False, ax=ax)
    ax.set_ylim(0, median_by_area["price_crore"].max() * 1.2)  # honest zero baseline
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3)
    ax.set_title("Median Price by Neighborhood")
    ax.set_xlabel("Neighborhood")
    ax.set_ylabel("Median Price (PKR Crore)")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.info(
        "**How to read:** Each bar is the middle (median) asking price of the homes "
        "in that neighborhood. Taller bar = pricier area. The axis starts at 0, so "
        "bar heights compare fairly. Bahria Town has no bar because it has no listings."
    )

    # --- Chart 2: median price by bedrooms ---------------------------------------
    median_by_bed = (
        listings_df.groupby("bedrooms", as_index=False)["price_crore"].median()
        .sort_values("bedrooms")
    )
    median_by_bed["bed_label"] = median_by_bed["bedrooms"].astype(str) + " Bed"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=median_by_bed, x="bed_label", y="price_crore",
                hue="bed_label", legend=False, order=median_by_bed["bed_label"], ax=ax)
    ax.set_ylim(0, median_by_bed["price_crore"].max() * 1.2)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3)
    ax.set_title("Median Price by Number of Bedrooms")
    ax.set_xlabel("Bedrooms")
    ax.set_ylabel("Median Price (PKR Crore)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.info(
        "**How to read:** Each bar is the median price for homes with that many "
        "bedrooms. Bars usually grow as bedrooms increase. The axis starts at 0, so "
        "a bar twice as tall really means twice the price."
    )

    # --- Chart 3: sqft vs price scatter --------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(data=listings_df, x="sqft", y="price_crore",
                    hue="area_name", s=110, ax=ax)
    ax.legend(title="Neighborhood", loc="upper left")
    ax.set_title("Area (Sq Ft) vs Price")
    ax.set_xlabel("Area (Sq Ft)")
    ax.set_ylabel("Price (PKR Crore)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.info(
        "**How to read:** Every dot is one home. Further right = bigger; higher up "
        "= pricier. Colors show the neighborhood, so dots of one color sitting higher "
        "than the rest mean that area costs more for the same size."
    )

# ----------------------------------------------------------------------------
# View 4: ETL audit
# ----------------------------------------------------------------------------
else:
    st.subheader("Raw vs Clean ETL Audit")
    if st.button("Re-Run Repeatable ETL Pipeline", type="primary"):
        _, fresh_report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
        st.session_state["housing_report"] = fresh_report
        st.success("ETL re-ran cleanly! Row counts are identical.")
    left, right = st.columns([2, 1])
    with left:
        st.markdown("**Raw listings (untouched):**")
        show_table(listings_raw_df)
        st.markdown("**Clean listings with Price per Sq Ft (stretch):**")
        show_table(add_price_per_sqft(listings_df))
    with right:
        st.markdown("**Quality report:**")
        st.json(st.session_state["housing_report"])
