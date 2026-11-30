"""Airbnb nightly price dashboard.

Run from the project root:
    streamlit run reports/dashboard/app.py
"""
import sys
from html import escape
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

# ---------------------------------------------------------------- design tokens
# Colours sampled from the reference template
NAVY = "#061953"         # page / sidebar background, primary ink
NAVY_DEEP = "#08207a"    # darkest data colour, strong pills
BAND = "#9eacdb"         # periwinkle band behind the cards
CARD = "#ffffff"
INK = "#11152c"          # table / body text
INK_MUTED = "#7c829a"    # secondary text (e.g. locations)
DIVIDER = "#f1f1f3"
LINE = "#3e4c91"         # sparkline / line colour
PILL_LIGHT, PILL_MID, PILL_PALE = "#c0ceee", "#2e49a2", "#e6eeff"
SCALE = [[0.0, "#9da9d7"], [0.25, "#6d7fbb"], [0.5, "#4f62a7"], [0.75, "#273d8c"],
         [1.0, NAVY_DEEP]]                           # calendar / map intensity scale
HEAT_SCALE = [[0.0, PILL_PALE]] + [[0.2 + 0.8 * p, c] for p, c in SCALE]

FONT = "'Segoe UI', 'Segoe UI Web (West European)', -apple-system, 'Helvetica Neue', sans-serif"
FONT_SEMIBOLD = "'Segoe UI Semibold', " + FONT
FONT_NUMBER = "'Bahnschrift', 'DIN Alternate', 'DIN', 'D-DIN', " + FONT

st.set_page_config(page_title="Airbnb Nightly Prices", page_icon="🏠", layout="wide")

st.markdown(f"""
<style>
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select,
[data-baseweb] {{ font-family: {FONT}; }}

/* Page and sidebar: deep navy */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{ background: {NAVY}; }}
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {{ background: {NAVY};
    border-right: none !important; box-shadow: none !important; }}
[data-testid="stSidebar"] * {{ color: #ffffff; }}
[data-testid="stSidebar"] h2 {{ font-family: {FONT_SEMIBOLD}; font-weight: 600; font-size: 1.5rem; }}
[data-testid="stSidebar"] label p {{ font-family: {FONT_SEMIBOLD}; font-weight: 600; font-size: 1rem; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{ color: {BAND}; }}
[data-testid="stSidebar"] [data-baseweb="select"] > div {{
    background: {CARD} !important; border: none !important; border-radius: 14px !important; }}
[data-testid="stSidebar"] div:has(> [data-testid="stMultiSelectTagsContainer"]) {{
    background: {CARD} !important; border: none !important; border-radius: 14px !important; }}
[data-testid="stSidebar"] div:has(> [data-testid="stMultiSelectTagsContainer"]) *,
[data-testid="stSidebar"] [data-baseweb="select"] * {{ color: {NAVY}; }}
[data-testid="stSidebar"] input::placeholder {{ color: {INK_MUTED} !important; opacity: 1; }}
span[data-baseweb="tag"] {{ background: {PILL_MID} !important; border-radius: 999px !important; }}
span[data-baseweb="tag"] * {{ color: #ffffff !important; }}
[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"] {{ color: {BAND}; }}
[data-baseweb="slider"] [role="slider"] {{ background: #ffffff; border: 3px solid {PILL_MID};
    box-shadow: none; }}
[data-testid="stSliderThumbValue"] {{ color: #ffffff !important; font-family: {FONT_NUMBER}; }}

/* Header on navy */
[data-testid="stMainBlockContainer"] {{ padding-top: 2.2rem; max-width: 1600px; }}
h1 {{ font-family: {FONT_SEMIBOLD}; font-weight: 600; color: #ffffff !important;
     font-size: 2.1rem !important; }}
[data-testid="stMain"] > div [data-testid="stCaptionContainer"] p {{ color: {BAND}; }}

/* Periwinkle band behind the cards */
.st-key-band_kpi, [data-testid="stTabPanel"] {{
    background: {BAND}; border-radius: 30px; padding: 22px 24px; }}

/* White rounded cards */
[class*="st-key-card"] {{
    background: {CARD}; border-radius: 22px; padding: 22px 24px 14px 24px; }}
.card-title {{ font-family: {FONT_SEMIBOLD}; font-weight: 600; color: {NAVY};
    font-size: 1.15rem; margin: 0 0 4px 0; }}
.card-head {{ display: flex; justify-content: space-between; align-items: baseline; }}
.card-stat {{ font-family: {FONT}; color: {INK_MUTED}; font-size: 0.95rem; }}
.card-stat b {{ font-family: {FONT_NUMBER}; font-weight: 500; color: {NAVY};
    font-size: 1.5rem; margin-left: 6px; }}

/* KPI cards */
.kpi {{ background: {CARD}; border-radius: 22px; padding: 18px 12px 20px 12px;
    text-align: center; height: 100%; }}
.kpi-title {{ font-family: {FONT_SEMIBOLD}; font-weight: 600; color: {NAVY};
    font-size: 1.1rem; line-height: 1.3; }}
.kpi-value {{ font-family: {FONT_NUMBER}; font-weight: 500; color: {NAVY};
    font-size: 2.7rem; line-height: 1.25; letter-spacing: 0.02em; }}

/* Tabs as navigation on navy */
[role="tablist"] {{ gap: 34px; background: transparent; border-bottom: none !important; }}
[data-testid="stTab"] {{ background: transparent; padding: 6px 2px 10px 2px; }}
[data-testid="stTab"] p {{ font-family: {FONT_SEMIBOLD}; font-weight: 600; font-size: 1.15rem;
    color: {BAND}; }}
[data-testid="stTab"][aria-selected="true"] p {{ color: #ffffff; font-size: 1.3rem; }}
[data-testid="stTabs"] hr {{ display: none; }}

/* Table in the "Recent Calls" style */
table.tbl {{ width: 100%; border-collapse: collapse; font-family: {FONT}; border: none !important; }}
table.tbl th, table.tbl td {{ border-left: none !important; border-right: none !important;
    border-top: none !important; background: transparent !important; }}
table.tbl th {{ font-family: {FONT_SEMIBOLD}; font-weight: 600; color: {NAVY}; text-align: left;
    padding: 10px 12px; border-bottom: 2px solid #d9dbe3; font-size: 1rem; }}
table.tbl td {{ color: {INK}; padding: 14px 12px; border-bottom: 1px solid {DIVIDER};
    font-size: 0.95rem; }}
.pill {{ display: inline-block; padding: 4px 18px; border-radius: 999px; font-size: 0.9rem;
    background: {PILL_LIGHT}; color: {NAVY}; }}
.pill.strong {{ background: {NAVY_DEEP}; color: #ffffff; }}

/* Inputs inside cards */
[class*="st-key-card"] label p {{ color: {NAVY}; font-family: {FONT_SEMIBOLD}; font-weight: 600; }}
[class*="st-key-card"] [data-baseweb="select"] > div,
[class*="st-key-card"] [data-baseweb="input"] {{ background: {PILL_PALE}; border: none;
    border-radius: 14px; }}
[class*="st-key-card"] [data-baseweb="select"] *, [class*="st-key-card"] input {{ color: {NAVY}; }}
[class*="st-key-card"] [data-testid="stCaptionContainer"] p {{ color: {INK_MUTED}; font-style: italic; }}
[class*="st-key-card"] code {{ background: {PILL_PALE}; color: {NAVY}; }}
[class*="st-key-card"] button {{ background: {PILL_PALE}; color: {NAVY}; border: none; }}
</style>
""", unsafe_allow_html=True)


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


# ---------------------------------------------------------------- design helpers
def style(fig, height=340):
    fig.update_layout(
        height=height, margin=dict(l=6, r=16, t=10, b=6),
        plot_bgcolor=CARD, paper_bgcolor=CARD, showlegend=False,
        font=dict(family=FONT, size=13, color=INK),
        hoverlabel=dict(bgcolor=CARD, bordercolor=NAVY_DEEP,
                        font=dict(family=FONT, color=NAVY, size=13)),
        coloraxis_showscale=False, bargap=0.25, barcornerradius=4)
    fig.update_xaxes(showgrid=False, linecolor="#d9dbe3", tickfont=dict(color=INK_MUTED),
                     title_font=dict(color=NAVY, family=FONT_SEMIBOLD))
    fig.update_yaxes(gridcolor=DIVIDER, zeroline=False, tickfont=dict(color=INK),
                     title_font=dict(color=NAVY, family=FONT_SEMIBOLD))
    fig.update_traces(selector=dict(type="bar"), marker_line_width=0,
                      textfont=dict(family=FONT, color=NAVY), textposition="outside",
                      cliponaxis=False)
    return fig


def chart_card(container, key, title, fig, height=340, stat=None):
    """White card with a title; `stat` = (label, value) shown on the right of the header."""
    with container.container(key=f"card_{key}"):
        right = (f'<span class="card-stat">{escape(stat[0])} <b>{escape(stat[1])}</b></span>'
                 if stat else "")
        st.markdown(f'<div class="card-head"><p class="card-title">{escape(title)}</p>{right}</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(style(fig, height), width="stretch")


def kpi(container, title, value, tooltip=""):
    container.markdown(
        f'<div class="kpi" title="{escape(tooltip)}"><div class="kpi-title">{escape(title)}</div>'
        f'<div class="kpi-value">{escape(value)}</div></div>', unsafe_allow_html=True)


def bars(data, x, y, text_fmt, **kw):
    """Bars coloured by value on the template's navy intensity scale."""
    value = x if kw.get("orientation") == "h" else y
    return px.bar(data, x=x, y=y, text_auto=text_fmt, color=value,
                  color_continuous_scale=SCALE, **kw)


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
with st.container(key="band_kpi"):
    k = st.columns(5, gap="medium")
    kpi(k[0], "Listings", f"{len(df):,}")
    kpi(k[1], "Markets", f"{df['city'].nunique()}")
    kpi(k[2], "Median price", f"{df['price'].median():,.0f}")
    if len(val) >= 30:
        err = (val["actual_price"] - val["predicted_price"])
        kpi(k[3], "Model MAE (selection)", f"{err.abs().mean():,.1f}")
        kpi(k[4], "Model RMSE (selection)", f"{np.sqrt((err**2).mean()):,.1f}",
            tooltip=f"Overall validation RMSE: {best['RMSE']:,.1f}, R² {best['R2']:.2f}")
    else:
        kpi(k[3], "Model MAE (overall)", f"{best['MAE']:,.1f}")
        kpi(k[4], "Model RMSE (overall)", f"{best['RMSE']:,.1f}")

st.write("")
tab_explore, tab_model, tab_estimate = st.tabs(["📊 Explore prices", "🤖 Model performance",
                                                "💡 Price estimator"])

# ---------------------------------------------------------------- tab 1: explore
with tab_explore:
    c1, c2 = st.columns(2, gap="medium")
    # Price bands of 50 (long tail grouped as 500+); median shown in the card header
    edges = list(range(0, 501, 50)) + [np.inf]
    labels = [f"{lo}–{hi}" for lo, hi in zip(edges[:-2], edges[1:-1])] + ["500+"]
    bands = (pd.cut(df["price"], bins=edges, labels=labels, right=False)
               .value_counts(sort=False).rename_axis("band").reset_index(name="listings"))
    bands["share"] = bands["listings"] / bands["listings"].sum()
    fig = go.Figure(go.Bar(
        x=bands["band"], y=bands["share"], marker_color="#4f62a7",
        text=[f"{s:.0%}" if s >= 0.005 else "" for s in bands["share"]],
        customdata=bands["listings"],
        hovertemplate="Price %{x}<br>%{customdata:,} listings (%{y:.1%})<extra></extra>"))
    style(fig.update_layout(xaxis_title="Nightly price (local currency)", yaxis_title="",
                            bargap=0.18))
    fig.update_yaxes(visible=False, range=[0, bands["share"].max() * 1.2])
    fig.update_xaxes(tickfont=dict(color=INK, size=12), linecolor="#d9dbe3")
    chart_card(c1, "hist", "Distribution of nightly price", fig,
               stat=("Median", f"{df['price'].median():,.0f}"))

    rt = (df.groupby("room_type")["price"].agg(listings="size", median="median")
            .reset_index().sort_values("median"))
    fig = bars(rt, "median", "room_type", ",.0f", orientation="h",
               hover_data={"listings": ":,"})
    chart_card(c2, "room", "Median price by room type",
               fig.update_layout(xaxis_title="Median nightly price", yaxis_title=""))

    c3, c4 = st.columns(2, gap="medium")
    city = (df.groupby("city")["price"].agg(listings="size", median="median")
              .nlargest(20, "listings").reset_index().sort_values("listings"))
    fig = bars(city, "listings", "city", ",", orientation="h", hover_data={"median": ":,.0f"})
    chart_card(c3, "city", "Top markets by listings",
               fig.update_layout(xaxis_title="Listings", yaxis_title=""), 560)

    acc = (df[df["accommodates"] <= 16].groupby("accommodates")["price"].median().reset_index())
    fig = px.line(acc, x="accommodates", y="price", markers=True,
                  color_discrete_sequence=[LINE])
    fig.update_traces(line_width=2, marker=dict(size=8, color=NAVY_DEEP),
                      hovertemplate="%{x} guests<br>median %{y:,.0f}<extra></extra>")
    chart_card(c4, "guests", "Median price by number of guests",
               fig.update_layout(xaxis_title="Guests accommodated",
                                 yaxis_title="Median nightly price"), 225)

    near = df[df["km_from_city_centre"] <= 30].copy()
    near["distance_band"] = pd.cut(near["km_from_city_centre"], bins=[0, 1, 2, 5, 10, 20, 30],
                                   labels=["<1", "1-2", "2-5", "5-10", "10-20", "20-30"])
    dist = near.groupby("distance_band", observed=True)["price"].median().reset_index()
    fig = bars(dist, "distance_band", "price", ",.0f")
    chart_card(c4, "dist", "Median price by distance from centre (km)",
               fig.update_layout(xaxis_title="km from city centre",
                                 yaxis_title="Median nightly price"), 225)

# ---------------------------------------------------------------- tab 2: model
with tab_model:
    c1, c2 = st.columns(2, gap="medium")
    comp = comparison.sort_values("RMSE", ascending=False)
    fig = bars(comp, "RMSE", "model", ".1f", orientation="h",
               hover_data={"MAE": ":.1f", "R2": ":.3f"})
    with c1.container(key="card_comp"):
        st.markdown('<p class="card-title">Validation RMSE by model (lower is better)</p>',
                    unsafe_allow_html=True)
        st.plotly_chart(style(fig.update_layout(yaxis_title=""), 230), width="stretch")
        rows = "".join(
            f"<tr><td>{'<span class=\"pill strong\">' if i == 0 else '<span class=\"pill\">'}"
            f"{escape(r.model)}</span></td><td>{r.RMSE:.1f}</td><td>{r.MAE:.1f}</td>"
            f"<td>{r.R2:.3f}</td></tr>"
            for i, r in enumerate(comparison.itertuples()))
        st.markdown(f'<table class="tbl"><tr><th>Model</th><th>RMSE</th><th>MAE</th><th>R2</th>'
                    f'</tr>{rows}</table><br>', unsafe_allow_html=True)

    top = importance.head(15).sort_values("rmse_increase")
    fig = bars(top, "rmse_increase", "feature", ".1f", orientation="h")
    chart_card(c2, "imp", "Top 15 features (permutation importance)",
               fig.update_layout(xaxis_title="RMSE increase when shuffled", yaxis_title=""), 520)

    c3, c4 = st.columns(2, gap="medium")
    if len(val):
        fig = go.Figure(go.Histogram2d(
            x=val["actual_price"], y=val["predicted_price"], nbinsx=60, nbinsy=60,
            colorscale=HEAT_SCALE, zmin=1, showscale=False,
            hovertemplate="actual %{x}<br>predicted %{y}<br>%{z} listings<extra></extra>"))
        fig.add_trace(go.Scatter(x=[0, 1000], y=[0, 1000], mode="lines",
                                 line=dict(color=NAVY, dash="dash", width=1), hoverinfo="skip"))
        fig.update_layout(xaxis_title="Actual price", yaxis_title="Predicted price")
        chart_card(c3, "pva", f"Predicted vs actual ({len(val):,} validation listings)", fig, 420)

        seg = (val.assign(abs_error=(val["actual_price"] - val["predicted_price"]).abs())
                  .groupby("room_type")["abs_error"].mean().reset_index().sort_values("abs_error"))
        fig = bars(seg, "abs_error", "room_type", ".1f", orientation="h")
        chart_card(c4, "seg", "Mean absolute error by room type",
                   fig.update_layout(xaxis_title="MAE", yaxis_title=""), 420)
    else:
        st.info("No validation listings in the current selection.")

# ---------------------------------------------------------------- tab 3: estimator
with tab_estimate:
    bundle = load_model()
    feats = load_feature_frame()

    with st.container(key="card_estimator"):
        st.markdown('<p class="card-title">Estimate a nightly price</p>', unsafe_allow_html=True)
        st.caption("Starts from a typical listing in the chosen market and room type, then "
                   "applies your inputs. The price is in that market's local currency.")
        c1, c2, c3 = st.columns(3, gap="medium")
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
    st.write("")
    m1, m2, m3 = st.columns(3, gap="medium")
    kpi(m1, "Estimated nightly price", f"{pred:,.0f}")
    kpi(m2, f"Median for {e_room.lower()} in {e_city}", f"{peers['price'].median():,.0f}")
    kpi(m3, "Comparable listings", f"{len(peers):,}")
    st.write("")
    with st.container(key="card_note"):
        st.caption(f"Model: `{bundle['name']}`. Typical error is about ±{best['MAE']:,.0f} (MAE).")
