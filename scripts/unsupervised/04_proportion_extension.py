"""Compare census proportion clustering with the count-based solution."""

from pathlib import Path
import sys

import click
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_duck_data  # noqa: E402


COUNT_COLUMNS = [
    "n_unhealthy",
    "n_healthy",
    "n_disabled",
    "n_no_cars",
    "n_unskilled",
    "n_unestablished",
    "n_long_term_sick",
]
PROPORTION_COLUMNS = [
    "p_unhealthy",
    "p_healthy",
    "p_disabled",
    "p_no_cars",
    "p_unskilled",
    "p_unestablished",
    "p_long_term_sick",
    "p_retired",
]


@click.command()
@click.option("--input-csv", type=click.Path(exists=True), required=True)
@click.option("--duck-file", type=click.Path(exists=True), required=True)
@click.option("--membership-csv", type=click.Path(exists=True), required=True)
@click.option("--out-dir", type=click.Path(), required=True)
@click.option("--k", type=int, default=4)
def main(input_csv, duck_file, membership_csv, out_dir, k):
    """Compare clusters from counts with clusters from census proportions."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    query = """
        SELECT geography_code, lsoa_name,
               p_unhealthy, p_healthy, p_disabled, p_no_cars,
               p_unskilled, p_unestablished, p_long_term_sick, p_retired
        FROM deprivation_indicators
    """
    proportion_data = load_duck_data(query, duck_file)
    count_data = pd.read_csv(input_csv)
    count_membership = pd.read_csv(membership_csv)

    data = (
        count_data[["geography_code", "lsoa_name", *COUNT_COLUMNS]]
        .merge(count_membership, on=["geography_code", "lsoa_name"])
        .merge(proportion_data, on=["geography_code", "lsoa_name"])
        .dropna()
        .reset_index(drop=True)
    )

    count_scaled = StandardScaler().fit_transform(data[COUNT_COLUMNS])
    proportion_scaled = StandardScaler().fit_transform(
        data[PROPORTION_COLUMNS]
    )
    count_labels = data["cluster"].to_numpy()
    proportion_model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10,
    ).fit(proportion_scaled)
    proportion_labels = proportion_model.labels_

    membership = data[["geography_code", "lsoa_name"]].copy()
    membership["cluster"] = proportion_labels
    membership.to_csv(out_dir / "proportion_membership.csv", index=False)

    profiles = data.groupby(proportion_labels)[PROPORTION_COLUMNS].mean()
    profiles.insert(0, "n_lsoas", data.groupby(proportion_labels).size())
    profiles.index.name = "cluster"
    profiles.to_csv(out_dir / "proportion_profiles.csv")

    silhouette_rows = []
    for candidate_k in range(2, 7):
        for label, values in (
            ("Counts", count_scaled),
            ("Proportions", proportion_scaled),
        ):
            candidate_labels = KMeans(
                n_clusters=candidate_k,
                random_state=42,
                n_init=10,
            ).fit_predict(values)
            silhouette_rows.append({
                "features": label,
                "k": candidate_k,
                "silhouette": silhouette_score(values, candidate_labels),
            })
    pd.DataFrame(silhouette_rows).to_csv(
        out_dir / "silhouette_by_k.csv", index=False
    )

    comparison = pd.DataFrame([{
        "n_lsoas": len(data),
        "k": k,
        "count_silhouette": silhouette_score(count_scaled, count_labels),
        "proportion_silhouette": silhouette_score(
            proportion_scaled, proportion_labels
        ),
        "adjusted_rand_index": adjusted_rand_score(
            count_labels, proportion_labels
        ),
    }])
    comparison.to_csv(out_dir / "count_vs_proportion_metrics.csv", index=False)

    ax = profiles.drop(columns="n_lsoas").T.plot(
        kind="bar",
        figsize=(11, 6),
        width=0.8,
    )
    ax.set_title(f"Mean census proportions by cluster (k={k})")
    ax.set_ylabel("Proportion of residents or households")
    ax.set_xlabel("Census measure")
    ax.tick_params(axis="x", labelrotation=35)
    ax.legend(title="Cluster")
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(out_dir / "proportion_profiles.jpg", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
