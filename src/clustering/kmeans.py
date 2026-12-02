import pandas as pd

from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

from src.focus_config import RANDOM_STATE
from src.focus_preprocessing import create_preprocessor


def create_kmeans_model(n_clusters=4):
    return Pipeline([
        ("preprocessing", create_preprocessor(scale=True)),
        ("clustering", KMeans(
            n_clusters=n_clusters,
            random_state=RANDOM_STATE,
            n_init=10
        ))
    ])


def find_optimal_clusters(X, min_k=2, max_k=8, X_validation=None):
    evaluation = X if X_validation is None else X_validation
    results = []

    for k in range(min_k, max_k + 1):
        model = create_kmeans_model(k)
        model.fit(X)
        labels = model.predict(evaluation)

        transformed = model.named_steps[
            "preprocessing"
        ].transform(evaluation)

        results.append({
            "k": k,
            "inertia": float(
                model.named_steps["clustering"].inertia_
            ),
            "silhouette": float(silhouette_score(
                transformed,
                labels,
                sample_size=min(3000, len(evaluation)),
                random_state=RANDOM_STATE
            )),
            "davies_bouldin": float(
                davies_bouldin_score(transformed, labels)
            ),
            "calinski_harabasz": float(
                calinski_harabasz_score(transformed, labels)
            )
        })

        print(f"Completed K={k}", flush=True)

    metrics = pd.DataFrame(results)

    best_k = int(
        metrics.loc[metrics["silhouette"].idxmax(), "k"]
    )

    return best_k, metrics


def train_kmeans(X, n_clusters):
    model = create_kmeans_model(n_clusters)
    model.fit(X)
    return model


def describe_clusters(model, X):
    labels = model.predict(X)

    imputed = model.named_steps[
        "preprocessing"
    ].named_steps["imputer"].transform(X)

    data = pd.DataFrame(imputed, columns=X.columns)
    data["cluster"] = labels

    profiles = data.groupby("cluster").mean()
    profiles["size"] = data.groupby("cluster").size()
    profiles["percentage"] = profiles["size"] / len(data) * 100

    return profiles
