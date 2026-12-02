import numpy as np

from src.focus_preprocessing import prepare_clustering_data
from src.focus_config import CLUSTER_FEATURES

from src.clustering.kmeans import (
    create_kmeans_model,
    find_optimal_clusters,
    describe_clusters
)


def get_sample():
    return prepare_clustering_data().sample(
        n=1000,
        random_state=42
    )


def test_clustering_dataset():
    X = prepare_clustering_data()

    assert len(X) == 30000
    assert "actual_productivity_score" not in X.columns
    assert list(X.columns) == CLUSTER_FEATURES


def test_kmeans_training():
    X = get_sample()
    model = create_kmeans_model(4)
    labels = model.fit_predict(X)

    assert len(labels) == len(X)
    assert len(np.unique(labels)) == 4


def test_cluster_prediction():
    X = get_sample()
    model = create_kmeans_model(4)
    model.fit(X)

    predictions = model.predict(X.head(10))

    assert len(predictions) == 10
    assert np.isin(predictions, [0, 1, 2, 3]).all()


def test_optimal_clusters():
    X = get_sample()

    best_k, metrics = find_optimal_clusters(
        X, min_k=2, max_k=4
    )

    assert best_k in [2, 3, 4]
    assert len(metrics) == 3
    assert metrics["silhouette"].between(-1, 1).all()


def test_cluster_profiles():
    X = get_sample()
    model = create_kmeans_model(4)
    model.fit(X)

    profiles = describe_clusters(model, X)

    assert len(profiles) == 4
    assert profiles["size"].sum() == len(X)
    assert np.isclose(profiles["percentage"].sum(), 100)
    assert not profiles.isna().any().any()
