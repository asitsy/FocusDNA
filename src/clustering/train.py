import json
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.decomposition import PCA

from src.focus_config import (
    ARTIFACTS_DIR,
    REPORTS_DIR,
    RANDOM_STATE
)

from src.focus_preprocessing import prepare_clustering_data

from src.clustering.kmeans import (
    find_optimal_clusters,
    train_kmeans,
    describe_clusters
)


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X = prepare_clustering_data()

    print("Dataset shape:", X.shape)
    print("Searching for optimal K...", flush=True)

    best_k, metrics = find_optimal_clusters(X)

    print("\nCLUSTERING METRICS:")
    print(metrics.to_string(index=False))
    print("\nBest K:", best_k)

    metrics.to_csv(
        REPORTS_DIR / "clustering_metrics.csv",
        index=False
    )

    model = train_kmeans(X, best_k)

    joblib.dump(
        model,
        ARTIFACTS_DIR / "kmeans_model.joblib"
    )

    profiles = describe_clusters(model, X)

    profiles.to_csv(
        REPORTS_DIR / "cluster_profiles.csv"
    )

    print("\nCLUSTER PROFILES:")
    print(profiles.round(2).to_string())

    labels = model.predict(X)

    transformed = model.named_steps[
        "preprocessing"
    ].transform(X)

    pca = PCA(n_components=2)
    coordinates = pca.fit_transform(transformed)

    joblib.dump(
        pca,
        ARTIFACTS_DIR / "clustering_pca.joblib"
    )

    projection = pd.DataFrame(
        coordinates,
        columns=["PC1", "PC2"]
    )

    projection["cluster"] = labels

    projection.to_csv(
        REPORTS_DIR / "cluster_projection.csv",
        index=False
    )

    plt.figure(figsize=(8, 5))
    plt.plot(metrics["k"], metrics["inertia"], marker="o")
    plt.xlabel("Number of clusters")
    plt.ylabel("Inertia")
    plt.title("Elbow Method")
    plt.xticks(metrics["k"])
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "elbow_method.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        metrics["k"],
        metrics["silhouette"],
        marker="o"
    )
    plt.axvline(best_k, linestyle="--", label="Best K")
    plt.xlabel("Number of clusters")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Analysis")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        REPORTS_DIR / "silhouette_analysis.png",
        dpi=200
    )
    plt.close()

    plt.figure(figsize=(10, 7))

    for cluster in sorted(projection["cluster"].unique()):
        subset = projection[
            projection["cluster"] == cluster
        ]

        plt.scatter(
            subset["PC1"],
            subset["PC2"],
            label=f"Cluster {cluster}",
            s=8,
            alpha=0.35
        )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("FocusDNA Behavioral Clusters")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        REPORTS_DIR / "behavioral_clusters.png",
        dpi=200
    )
    plt.close()

    centers = model.named_steps[
        "clustering"
    ].cluster_centers_

    center_profiles = pd.DataFrame(
        centers,
        columns=X.columns
    )

    plt.figure(figsize=(13, 5))
    plt.imshow(
        center_profiles,
        aspect="auto",
        cmap="coolwarm"
    )
    plt.colorbar(label="Standardized feature value")
    plt.xticks(
        range(len(X.columns)),
        X.columns,
        rotation=60,
        ha="right"
    )
    plt.yticks(
        range(best_k),
        [f"Cluster {i}" for i in range(best_k)]
    )
    plt.title("Behavioral Cluster Profiles")
    plt.tight_layout()
    plt.savefig(
        REPORTS_DIR / "cluster_heatmap.png",
        dpi=200
    )
    plt.close()

    summary = {
        "best_k": best_k,
        "samples": len(X),
        "features": len(X.columns),
        "pca_explained_variance": float(
            pca.explained_variance_ratio_.sum()
        ),
        "metrics": metrics.to_dict(orient="records")
    }

    with open(
        REPORTS_DIR / "clustering_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nClustering completed successfully.")


if __name__ == "__main__":
    main()
