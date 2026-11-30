"""Step 2 - Engineer model features from cleaned data and save to data/processed.

Anything learned from data (reference date, top amenities, city centres, category
levels) is learned from TRAIN only and then applied to both train and test.
"""
import re

import numpy as np
import pandas as pd

from src.config import (CATEGORICAL_FEATURES, ID_COL, INTERIM_TEST, INTERIM_TRAIN,
                        PROCESSED_DIR, PROCESSED_TEST, PROCESSED_TRAIN, TARGET,
                        TOP_N_AMENITIES)

NUMERIC_PASSTHROUGH = [
    "host_response_rate", "host_acceptance_rate", "host_is_superhost",
    "host_listings_count", "host_total_listings_count", "host_has_profile_pic",
    "host_identity_verified", "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "has_availability", "availability_30", "availability_60",
    "availability_90", "availability_365", "availability_eoy", "number_of_reviews",
    "number_of_reviews_ltm", "number_of_reviews_l30d", "number_of_reviews_ly",
    "estimated_occupancy_l365d", "review_scores_rating", "review_scores_accuracy",
    "review_scores_cleanliness", "review_scores_checkin",
    "review_scores_communication", "review_scores_location", "review_scores_value",
    "reviews_per_month",
]
# Deliberately excluded: estimated_revenue_l365d (= price x occupancy -> target leak),
# free text, host_name, host_location, host_neighbourhood, ids.


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


def fit_params(train: pd.DataFrame) -> dict:
    amenity_counts = train["amenities"].explode().value_counts()
    return {
        "ref_date": train["last_review"].max(),
        "top_amenities": amenity_counts.head(TOP_N_AMENITIES).index.tolist(),
        "city_centres": train.groupby("city")[["latitude", "longitude"]].median(),
        "categories": {c: sorted(train[c].dropna().unique()) for c in CATEGORICAL_FEATURES},
    }


def build_features(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = df[[ID_COL] + NUMERIC_PASSTHROUGH].copy()

    for col in CATEGORICAL_FEATURES:
        out[col] = pd.Categorical(df[col], categories=params["categories"][col])

    # Time-based features (days before the dataset snapshot)
    ref = params["ref_date"]
    out["host_days"] = (ref - df["host_since"]).dt.days
    out["days_since_first_review"] = (ref - df["first_review"]).dt.days
    out["days_since_last_review"] = (ref - df["last_review"]).dt.days

    # Capacity ratios
    out["beds_per_guest"] = df["beds"] / df["accommodates"]
    out["bedrooms_per_guest"] = df["bedrooms"] / df["accommodates"]
    out["bathrooms_per_guest"] = df["bathrooms"] / df["accommodates"]

    # Location relative to the city's centre of listings
    centres = params["city_centres"].reindex(df["city"]).to_numpy()
    dlat = np.radians(df["latitude"].to_numpy() - centres[:, 0])
    dlon = np.radians(df["longitude"].to_numpy() - centres[:, 1]) * np.cos(np.radians(centres[:, 0]))
    out["km_from_city_centre"] = 6371 * np.sqrt(dlat**2 + dlon**2)

    # Lists and text
    out["n_amenities"] = df["amenities"].map(len)
    out["n_host_verifications"] = df["host_verifications"].map(len)
    amenity_sets = df["amenities"].map(set)
    amenity_flags = {
        f"amenity_{_slug(a)}": amenity_sets.map(lambda s, a=a: a in s).astype("int8")
        for a in params["top_amenities"]
    }
    out = pd.concat([out, pd.DataFrame(amenity_flags, index=df.index)], axis=1)
    out["name_len"] = df["name"].str.len()
    out["description_len"] = df["description"].str.len()
    out["has_neighborhood_overview"] = (df["neighborhood_overview"].str.len() > 0).astype("int8")
    out["has_host_about"] = (df["host_about"].str.len() > 0).astype("int8")
    out["is_property_entire"] = df["property_type"].str.startswith("Entire").astype("int8")

    # Kept for analysis / optional override only - never a model feature
    out["leak_revenue_per_night"] = (
        df["estimated_revenue_l365d"] / df["estimated_occupancy_l365d"].replace(0, np.nan)
    )
    if TARGET in df:
        out[TARGET] = df[TARGET]
    return out


def main() -> None:
    train = pd.read_parquet(INTERIM_TRAIN)
    test = pd.read_parquet(INTERIM_TEST)
    params = fit_params(train)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tr, te = build_features(train, params), build_features(test, params)
    tr.to_parquet(PROCESSED_TRAIN, index=False)
    te.to_parquet(PROCESSED_TEST, index=False)
    print(f"Features: train {tr.shape}, test {te.shape} -> {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
