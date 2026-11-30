"""Airbnb nightly price dashboard.

Run from the project root:
    streamlit run reports/dashboard/app.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (BEST_MODEL, PREDICTIONS_DIR, PRICE_MAX, PRICE_MIN,  # noqa: E402
                        PROCESSED_TRAIN, TABLES_DIR)

BLUE, BLUE_DARK, INK_2 = "#257de0", "#1757ac", "#666666"

st.set_page_config(page_title="Airbnb Nightly Prices", page_icon="🏠", layout="wide")


# ---------------------------------------------------------------- data loading
@st.cache_data(show_spinner="Loading listings...")
def load_listings() -> pd.DataFrame:
    cols = ["id", "city", "room_type", "property_type", "accommodates", "bedrooms",
            "bathrooms", "km_from_city_centre", "n_amenities", "review_scores_rating", "price"]
    df = pd.read_parquet(PROCESSED_TRAIN, columns=cols)
    for c in ["city", "room_type", "property_type"]:
        df[c] = df[c].astype(str)
    return df


@st.cache_data
def load_tables():
    return (pd.read_csv(TABLES_DIR / "model_comparison.csv"),
            pd.read_csv(TABLES_DIR / "feature_importance.csv"),
            pd.read_csv(PREDICTIONS_DIR / "validation_predictions.csv"))


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    return joblib.load(BEST_MODEL)


@st.cache_data(show_spinner=False)
def load_feature_frame() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_TRAIN)


def style(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=12), title_x=0, showlegend=False)
    fig.update_xaxes(showgrid=False, linecolor=INK_2)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.2)")
    return fig


listings = load_listings()
comparison, importance, validation = load_tables()

# ---------------------------------------------------------------- sidebar filters
st.sidebar.header("Filters")
all_cities = listings["city"].value_counts().index.tolist()
cities = st.sidebar.multiselect("City / market", all_cities, placeholder="All markets")
room_types = st.sidebar.multiselect("Room type", sorted(listings["room_type"].unique()),
                                    placeholder="All room types")
guests = st.sidebar.slider("Accommodates (guests)", 1, int(listings["accommodates"].max()),
                           (1, int(listings["accommodates"].max())))
st.sidebar.caption("Prices are in each market's **local currency**. Compare medians "
                   "across cities with care.")

mask = listings["accommodates"].between(*guests)
if cities:
    mask &= listings["city"].isin(cities)
if room_types:
    mask &= listings["room_type"].isin(room_types)
df = listings[mask]
val_mask = validation["id"].isin(df["id"])
val = validation[val_mask]

# ---------------------------------------------------------------- header + KPIs
st.title("Airbnb Nightly Prices")
st.caption("Exploratory analysis and gradient-boosting price model, "
           f"{len(listings):,} training listings in {listings['city'].nunique()} markets")

if df.empty:
    st.warning("No listings match these filters.")
    st.stop()

best = comparison.sort_values("RMSE").iloc[0]
k = st.columns(5)
k[0].metric("Listings", f"{len(df):,}")
k[1].metric("Markets", f"{df['city'].nunique()}")
k[2].metric("Median price", f"{df['price'].median():,.0f}")
if len(val) >= 30:
    err = (val["actual_price"] - val["predicted_price"])
    k[3].metric("Model MAE (selection)", f"{err.abs().mean():,.1f}")
    k[4].metric("Model RMSE (selection)", f"{np.sqrt((err**2).mean()):,.1f}",
                help=f"Overall validation RMSE: {best['RMSE']:,.1f}, R² {best['R2']:.2f}")
else:
    k[3].metric("Model MAE (overall)", f"{best['MAE']:,.1f}")
    k[4].metric("Model RMSE (overall)", f"{best['RMSE']:,.1f}")

tab_explore, tab_model, tab_estimate = st.tabs(["📊 Explore prices", "🤖 Model performance",
                                                "💡 Price estimator"])

# ---------------------------------------------------------------- tab 1: explore
with tab_explore:
    c1, c2 = st.columns(2)
    fig = px.histogram(df, x="price", nbins=80, color_discrete_sequence=[BLUE],
                       title="Distribution of nightly price")
    fig.add_vline(df["price"].median(), line_dash="dash", line_color=INK_2,
                  annotation_text=f"median {df['price'].median():,.0f}")
    fig.update_traces(marker_line_width=0.5, marker_line_color="white",
                      hovertemplate="Price %{x}<br>%{y:,} listings<extra></extra>")
    c1.plotly_chart(style(fig.update_layout(xaxis_title="Nightly price", yaxis_title="Listings")),
                    width="stretch")

    rt = (df.groupby("room_type")["price"].agg(listings="size", median="median")
            .reset_index().sort_values("median"))
    fig = px.bar(rt, x="median", y="room_type", orientation="h", text_auto=",.0f",
                 color_discrete_sequence=[BLUE], title="Median price by room type",
                 hover_data={"listings": ":,"})
    c2.plotly_chart(style(fig.update_layout(xaxis_title="Median nightly price", yaxis_title="")),
                    width="stretch")

    c3, c4 = st.columns(2)
    city = (df.groupby("city")["price"].agg(listings="size", median="median")
              .nlargest(20, "listings").reset_index().sort_values("listings"))
    fig = px.bar(city, x="listings", y="city", orientation="h", text_auto=",",
                 color_discrete_sequence=[BLUE], title="Top markets by listings",
                 hover_data={"median": ":,.0f"})
    c3.plotly_chart(style(fig.update_layout(xaxis_title="Listings", yaxis_title=""), 520),
                    width="stretch")

    acc = (df[df["accommodates"] <= 16].groupby("accommodates")["price"].median().reset_index())
    fig = px.line(acc, x="accommodates", y="price", markers=True,
                  color_discrete_sequence=[BLUE], title="Median price by number of guests")
    fig.update_traces(line_width=2, marker_size=8,
                      hovertemplate="%{x} guests<br>median %{y:,.0f}<extra></extra>")
    c4.plotly_chart(style(fig.update_layout(xaxis_title="Guests accommodated",
                                            yaxis_title="Median nightly price"), 260),
                    width="stretch")

    near = df[df["km_from_city_centre"] <= 30].copy()
    near["distance_band"] = pd.cut(near["km_from_city_centre"], bins=[0, 1, 2, 5, 10, 20, 30],
                                   labels=["<1", "1-2", "2-5", "5-10", "10-20", "20-30"])
    dist = near.groupby("distance_band", observed=True)["price"].median().reset_index()
    fig = px.bar(dist, x="distance_band", y="price", text_auto=",.0f",
                 color_discrete_sequence=[BLUE], title="Median price by distance from centre (km)")
    c4.plotly_chart(style(fig.update_layout(xaxis_title="km from city centre",
                                            yaxis_title="Median nightly price"), 260),
                    width="stretch")

# ---------------------------------------------------------------- tab 2: model
with tab_model:
    c1, c2 = st.columns(2)
    comp = comparison.sort_values("RMSE", ascending=False)
    fig = px.bar(comp, x="RMSE", y="model", orientation="h", text_auto=".1f",
                 color_discrete_sequence=[BLUE], hover_data={"MAE": ":.1f", "R2": ":.3f"},
                 title="Validation RMSE by model (lower is better)")
    c1.plotly_chart(style(fig.update_layout(yaxis_title=""), 260), width="stretch")
    c1.dataframe(comparison.style.format({"RMSE": "{:.1f}", "MAE": "{:.1f}", "R2": "{:.3f}"}),
                 hide_index=True, width="stretch")

    top = importance.head(15).sort_values("rmse_increase")
    fig = px.bar(top, x="rmse_increase", y="feature", orientation="h", text_auto=".1f",
                 color_discrete_sequence=[BLUE], title="Top 15 features (permutation importance)")
    c2.plotly_chart(style(fig.update_layout(xaxis_title="RMSE increase when shuffled",
                                            yaxis_title=""), 480), width="stretch")

    c3, c4 = st.columns(2)
    if len(val):
        fig = go.Figure(go.Histogram2d(
            x=val["actual_price"], y=val["predicted_price"], nbinsx=60, nbinsy=60,
            colorscale="Blues", zmin=1, hovertemplate="actual %{x}<br>predicted %{y}"
                                                      "<br>%{z} listings<extra></extra>"))
        fig.add_trace(go.Scatter(x=[0, 1000], y=[0, 1000], mode="lines",
                                 line=dict(color=INK_2, dash="dash", width=1), hoverinfo="skip"))
        fig.update_layout(title=f"Predicted vs actual ({len(val):,} validation listings)",
                          xaxis_title="Actual price", yaxis_title="Predicted price")
        c3.plotly_chart(style(fig, 420), width="stretch")

        seg = (val.assign(abs_error=(val["actual_price"] - val["predicted_price"]).abs())
                  .groupby("room_type")["abs_error"].mean().reset_index().sort_values("abs_error"))
        fig = px.bar(seg, x="abs_error", y="room_type", orientation="h", text_auto=".1f",
                     color_discrete_sequence=[BLUE], title="Mean absolute error by room type")
        c4.plotly_chart(style(fig.update_layout(xaxis_title="MAE", yaxis_title=""), 420),
                        width="stretch")
    else:
        st.info("No validation listings in the current selection.")

# ---------------------------------------------------------------- tab 3: estimator
with tab_estimate:
    st.subheader("Estimate a nightly price")
    st.caption("Starts from a typical listing in the chosen market and room type, then applies "
               "your inputs. The price is in that market's local currency.")
    bundle = load_model()
    feats = load_feature_frame()

    c1, c2, c3 = st.columns(3)
    e_city = c1.selectbox("City / market", all_cities, index=all_cities.index("London")
                          if "London" in all_cities else 0)
    e_room = c1.selectbox("Room type", sorted(listings["room_type"].unique()))
    e_acc = c2.number_input("Guests", 1, 16, 2)
    e_bed = c2.number_input("Bedrooms", 0, 10, 1)
    e_bath = c3.number_input("Bathrooms", 0.0, 10.0, 1.0, step=0.5)
    e_km = c3.number_input("km from city centre", 0.0, 100.0, 3.0, step=0.5)

    peers = feats[(feats["city"].astype(str) == e_city) & (feats["room_type"].astype(str) == e_room)]
    if peers.empty:
        peers = feats[feats["city"].astype(str) == e_city]
    row = peers[bundle["features"]].iloc[[0]].copy()
    for col in bundle["features"]:
        if not isinstance(row[col].dtype, pd.CategoricalDtype):
            row[col] = peers[col].median()
    row["property_type"] = peers["property_type"].mode().iloc[0]
    row["room_type"] = pd.Categorical([e_room], categories=feats["room_type"].cat.categories)
    row["accommodates"], row["bedrooms"], row["bathrooms"] = e_acc, e_bed, e_bath
    row["km_from_city_centre"] = e_km
    row["beds_per_guest"] = peers["beds"].median() / max(e_acc, 1)
    row["bedrooms_per_guest"] = e_bed / max(e_acc, 1)
    row["bathrooms_per_guest"] = e_bath / max(e_acc, 1)

    pred = float(np.clip(bundle["model"].predict(row)[0], PRICE_MIN, PRICE_MAX))
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated nightly price", f"{pred:,.0f}")
    m2.metric(f"Median for {e_room.lower()} in {e_city}", f"{peers['price'].median():,.0f}")
    m3.metric("Comparable listings", f"{len(peers):,}")
    st.caption(f"Model: `{bundle['name']}`. Typical error is about ±{best['MAE']:,.0f} (MAE).")
