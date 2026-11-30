"""Step 4 - Produce EDA and model figures, saved to reports/figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import FIGURES_DIR, INTERIM_TRAIN, PREDICTIONS_DIR, TABLES_DIR  # noqa: E402

BLUE = "#257de0"        # single-series colour
INK = "#191919"         # primary text
INK_2 = "#666666"       # secondary text / axes
GRID = "#e5e5e5"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK_2, "ytick.color": INK_2,
})


def _save(fig, name: str) -> None:
    fig.savefig(FIGURES_DIR / name)
    plt.close(fig)
    print(f"  {name}")


def _hbar(ax, labels, values, fmt="{:,.0f}"):
    y = np.arange(len(labels))
    ax.barh(y, values, color=BLUE, height=0.7)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt.format(v), va="center", color=INK, fontsize=8)
    ax.margins(x=0.12)


def eda_figures() -> None:
    df = pd.read_parquet(INTERIM_TRAIN, columns=["price", "room_type", "city"])

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["price"], bins=100, color=BLUE, edgecolor="white", linewidth=0.3)
    ax.axvline(df["price"].median(), color=INK, linestyle="--", linewidth=1)
    ax.text(df["price"].median(), ax.get_ylim()[1] * 0.95,
            f"  median {df['price'].median():,.0f}", color=INK, fontsize=9, va="top")
    ax.set(title="Nightly prices are right-skewed (capped at 1,000)",
           xlabel="Nightly price (local currency)", ylabel="Listings")
    ax.grid(axis="x", visible=False)
    _save(fig, "01_price_distribution.png")

    med = df.groupby("room_type")["price"].median().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    _hbar(ax, med.index, med.values)
    ax.set(title="Median nightly price by room type", xlabel="Median price (local currency)")
    _save(fig, "02_median_price_by_room_type.png")

    top = df.groupby("city")["price"].agg(["size", "median"]).nlargest(20, "size")
    fig, ax = plt.subplots(figsize=(7, 6))
    _hbar(ax, top.index, top["size"].values)
    ax.set(title="Top 20 markets by number of listings", xlabel="Listings")
    _save(fig, "03_listings_by_city_top20.png")


def model_figures() -> None:
    comp = pd.read_csv(TABLES_DIR / "model_comparison.csv").sort_values("RMSE")
    fig, ax = plt.subplots(figsize=(7, 2.6))
    _hbar(ax, comp["model"], comp["RMSE"].values, fmt="{:,.1f}")
    ax.set(title="Validation RMSE by model (lower is better)", xlabel="RMSE")
    _save(fig, "04_model_comparison.png")

    imp = pd.read_csv(TABLES_DIR / "feature_importance.csv").head(20)
    fig, ax = plt.subplots(figsize=(7, 6))
    _hbar(ax, imp["feature"], imp["rmse_increase"].values, fmt="{:,.1f}")
    ax.set(title="Top 20 features (permutation importance)",
           xlabel="Increase in validation RMSE when shuffled")
    _save(fig, "05_feature_importance_top20.png")

    val = pd.read_csv(PREDICTIONS_DIR / "validation_predictions.csv")
    fig, ax = plt.subplots(figsize=(6, 6))
    hb = ax.hexbin(val["actual_price"], val["predicted_price"], gridsize=60,
                   cmap="Blues", mincnt=1, bins="log", linewidths=0)
    ax.plot([0, 1000], [0, 1000], color=INK, linestyle="--", linewidth=1)
    ax.set(xlim=(0, 1000), ylim=(0, 1000), title="Predicted vs actual (validation set)",
           xlabel="Actual nightly price", ylabel="Predicted nightly price")
    ax.grid(False)
    fig.colorbar(hb, ax=ax, label="Listings (log scale)", shrink=0.8)
    _save(fig, "06_predicted_vs_actual.png")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Saving figures to {FIGURES_DIR}")
    eda_figures()
    model_figures()


if __name__ == "__main__":
    main()
