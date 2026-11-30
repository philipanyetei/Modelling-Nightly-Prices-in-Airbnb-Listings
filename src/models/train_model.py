"""Step 3 - Compare models on a hold-out set, refit the best, predict the test set.

Outputs
    models/best_model.joblib
    reports/tables/model_comparison.csv
    reports/tables/feature_importance.csv
    reports/tables/validation_error_by_room_type.csv
    reports/predictions/validation_predictions.csv
    reports/predictions/submission.csv
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.config import (BEST_MODEL, ID_COL, MODELS_DIR, PREDICTIONS_DIR, PRICE_MAX,
                        PRICE_MIN, PROCESSED_TEST, PROCESSED_TRAIN, RANDOM_STATE,
                        RAW_SAMPLE_SUBMISSION, TABLES_DIR, TARGET,
                        USE_REVENUE_LEAK_OVERRIDE, VALID_SIZE)

NON_FEATURES = [ID_COL, TARGET, "leak_revenue_per_night"]


class GroupMedianBaseline:
    """Median price per city x room type (falls back to city, then global median)."""

    keys = ["city", "room_type"]

    def fit(self, X, y):
        df = X[self.keys].astype(str).assign(y=y.to_numpy())
        self.by_pair = df.groupby(self.keys)["y"].median()
        self.by_city = df.groupby("city")["y"].median()
        self.global_ = float(np.median(y))
        return self

    def predict(self, X):
        keys = X[self.keys].astype(str)
        pair = pd.MultiIndex.from_frame(keys)
        pred = pd.Series(self.by_pair.reindex(pair).to_numpy(), index=X.index)
        pred = pred.fillna(pd.Series(self.by_city.reindex(keys["city"]).to_numpy(), index=X.index))
        return pred.fillna(self.global_).to_numpy()


def _hgb(loss: str = "squared_error") -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss=loss, learning_rate=0.05, max_iter=2000, max_leaf_nodes=127,
        min_samples_leaf=40, l2_regularization=1.0, categorical_features="from_dtype",
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=50,
        random_state=RANDOM_STATE,
    )


def candidates() -> dict:
    return {
        "baseline_city_roomtype_median": GroupMedianBaseline(),
        "hgb_log_price": TransformedTargetRegressor(
            regressor=_hgb(), func=np.log1p, inverse_func=np.expm1),
        "hgb_raw_price": _hgb(),
    }


def evaluate(y_true, y_pred) -> dict:
    return {
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def main() -> None:
    train = pd.read_parquet(PROCESSED_TRAIN)
    test = pd.read_parquet(PROCESSED_TEST)
    features = [c for c in train.columns if c not in NON_FEATURES]
    X, y = train[features], train[TARGET]

    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=VALID_SIZE, random_state=RANDOM_STATE)

    rows, fitted, val_preds = [], {}, {}
    for name, model in candidates().items():
        model.fit(X_tr, y_tr)
        pred = np.clip(model.predict(X_va), PRICE_MIN, PRICE_MAX)
        rows.append({"model": name, **evaluate(y_va, pred)})
        fitted[name], val_preds[name] = model, pred
        print(f"{name:32s} " + "  ".join(f"{k}={v:,.3f}" for k, v in rows[-1].items() if k != "model"))

    comparison = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    best_name = comparison.loc[0, "model"]
    print(f"\nBest model on validation RMSE: {best_name}")

    for d in (MODELS_DIR, TABLES_DIR, PREDICTIONS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(TABLES_DIR / "model_comparison.csv", index=False)

    # Validation predictions + error by segment (where does the model struggle?)
    val = pd.DataFrame({
        ID_COL: train.loc[X_va.index, ID_COL], "city": X_va["city"].astype(str),
        "room_type": X_va["room_type"].astype(str), "actual_price": y_va,
        "predicted_price": val_preds[best_name],
    })
    val.to_csv(PREDICTIONS_DIR / "validation_predictions.csv", index=False)
    seg = (val.assign(abs_error=(val.actual_price - val.predicted_price).abs())
              .groupby("room_type")
              .agg(listings=("abs_error", "size"), median_price=("actual_price", "median"),
                   MAE=("abs_error", "mean"))
              .sort_values("listings", ascending=False))
    seg.to_csv(TABLES_DIR / "validation_error_by_room_type.csv")

    # Feature importance (permutation, on a validation sample)
    sample = X_va.sample(min(10_000, len(X_va)), random_state=RANDOM_STATE)
    imp = permutation_importance(
        fitted[best_name], sample, y_va.loc[sample.index], n_repeats=3,
        scoring="neg_root_mean_squared_error", random_state=RANDOM_STATE, n_jobs=1)
    (pd.DataFrame({"feature": features, "rmse_increase": imp.importances_mean,
                   "std": imp.importances_std})
       .sort_values("rmse_increase", ascending=False)
       .to_csv(TABLES_DIR / "feature_importance.csv", index=False))

    # Refit the winner on all training data and predict the test set
    final = candidates()[best_name].fit(X, y)
    joblib.dump({"model": final, "features": features, "name": best_name}, BEST_MODEL)

    test_pred = np.clip(final.predict(test[features]), PRICE_MIN, PRICE_MAX)
    if USE_REVENUE_LEAK_OVERRIDE:
        leak = test["leak_revenue_per_night"]
        test_pred = np.where(leak.notna(), leak, test_pred)
    submission = pd.DataFrame({ID_COL: test[ID_COL], TARGET: np.round(test_pred, 2)})

    # The sample submission only defines the format: its ids are a random draw
    # (mostly train ids), so ids are checked against the test set instead.
    expected = pd.read_csv(RAW_SAMPLE_SUBMISSION, nrows=5)
    assert list(submission.columns) == list(expected.columns)
    assert submission[ID_COL].is_unique and len(submission) == len(test)
    assert submission[TARGET].notna().all()
    submission.to_csv(PREDICTIONS_DIR / "submission.csv", index=False)
    print(f"Saved model -> {BEST_MODEL}\nSaved submission ({len(submission):,} rows) -> "
          f"{PREDICTIONS_DIR / 'submission.csv'}")


if __name__ == "__main__":
    main()
