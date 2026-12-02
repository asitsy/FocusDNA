import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.focus_config import (
    DATA_PATH,
    TARGET,
    CLASS_TARGET,
    BEHAVIOR_FEATURES,
    CLUSTER_FEATURES,
    LOW_THRESHOLD,
    HIGH_THRESHOLD,
    RANDOM_STATE,
    TEST_SIZE
)


def productivity_class(score):
    if score < LOW_THRESHOLD:
        return 0
    elif score < HIGH_THRESHOLD:
        return 1
    return 2


def load_dataset():
    return pd.read_csv(DATA_PATH)


def prepare_features(df):
    return df[BEHAVIOR_FEATURES].astype(float).copy()


def prepare_classification_data():
    df = load_dataset()
    df = df.dropna(subset=[TARGET]).copy()

    df[CLASS_TARGET] = df[TARGET].apply(
        productivity_class
    )

    X = prepare_features(df)
    y = df[CLASS_TARGET]

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )


def create_preprocessor(scale=True):
    steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale:
        steps.append(
            ("scaler", StandardScaler())
        )

    return Pipeline(steps)


def prepare_clustering_data():
    df = load_dataset()
    return prepare_features(df)[CLUSTER_FEATURES]


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = (
        prepare_classification_data()
    )

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting class distribution:")
    print(y_test.value_counts().sort_index())
