"""Step 1 - Load raw train/test, apply identical type cleaning, save to data/interim.

Only row-independent cleaning happens here (no statistics learned from the data),
so train and test can be cleaned the same way without leakage.
"""
import ast

import pandas as pd

from src.config import INTERIM_DIR, INTERIM_TEST, INTERIM_TRAIN, RAW_TEST, RAW_TRAIN, TARGET

PERCENT_COLS = ["host_response_rate", "host_acceptance_rate"]
BOOL_COLS = ["host_is_superhost", "host_has_profile_pic", "host_identity_verified",
             "has_availability"]
DATE_COLS = ["host_since", "first_review", "last_review"]
LIST_COLS = ["amenities", "host_verifications"]


def _safe_text(value):
    """Replace invalid unicode (lone surrogates) so the text can be saved as UTF-8."""
    return value.encode("utf-8", "replace").decode("utf-8") if isinstance(value, str) else value


def _parse_list(value) -> list:
    if not isinstance(value, str):
        return []
    try:
        parsed = ast.literal_eval(value)
        if not isinstance(parsed, (list, tuple)):
            return []
        # escaped emoji (e.g. "\ud83d") decode to lone surrogates - replace them
        return [_safe_text(str(x)) for x in parsed]
    except (ValueError, SyntaxError):
        return []


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes("object"):
        df[col] = df[col].map(_safe_text)
    for col in PERCENT_COLS:
        df[col] = pd.to_numeric(df[col].str.rstrip("%"), errors="coerce") / 100
    for col in BOOL_COLS:
        df[col] = df[col].map({"t": 1, "f": 0}).astype("Float64").astype(float)
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in LIST_COLS:
        df[col] = df[col].map(_parse_list)
    for col in ["name", "description", "neighborhood_overview", "host_about"]:
        df[col] = df[col].fillna("").astype(str)
    return df


def main() -> None:
    train = pd.read_csv(RAW_TRAIN, low_memory=False)
    test = pd.read_csv(RAW_TEST, low_memory=False)
    assert TARGET in train and TARGET not in test

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    clean(train).to_parquet(INTERIM_TRAIN, index=False)
    clean(test).to_parquet(INTERIM_TEST, index=False)
    print(f"Cleaned train {train.shape} and test {test.shape} -> {INTERIM_DIR}")


if __name__ == "__main__":
    main()
