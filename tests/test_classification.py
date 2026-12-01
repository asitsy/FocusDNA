import numpy as np

from src.focus_config import BEHAVIOR_FEATURES

from src.focus_preprocessing import (
    productivity_class,
    prepare_classification_data
)

from src.classification.knn import create_knn_model
from src.classification.decision_tree import create_tree_model


def test_productivity_classes():
    assert productivity_class(2) == 0
    assert productivity_class(3.5) == 1
    assert productivity_class(5) == 1
    assert productivity_class(6.5) == 2
    assert productivity_class(8) == 2


def test_dataset_split():
    X_train, X_test, y_train, y_test = (
        prepare_classification_data()
    )

    assert len(X_train) + len(X_test) == 27635
    assert X_train.shape[1] == len(BEHAVIOR_FEATURES)
    assert set(y_train.unique()) == {0, 1, 2}
    assert set(y_test.unique()) == {0, 1, 2}

    assert set(X_train.index).isdisjoint(X_test.index)


def test_knn_prediction():
    X_train, X_test, y_train, _ = (
        prepare_classification_data()
    )

    model = create_knn_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test.head(20))

    assert len(predictions) == 20
    assert np.isin(predictions, [0, 1, 2]).all()


def test_decision_tree_prediction():
    X_train, X_test, y_train, _ = (
        prepare_classification_data()
    )

    model = create_tree_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test.head(20))

    assert len(predictions) == 20
    assert np.isin(predictions, [0, 1, 2]).all()
