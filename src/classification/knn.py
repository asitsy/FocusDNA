from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from src.focus_preprocessing import create_preprocessor


def create_knn_model():
    return Pipeline([
        ("preprocessing", create_preprocessor(scale=True)),
        ("classifier", KNeighborsClassifier())
    ])


def train_knn(X_train, y_train):
    model = create_knn_model()

    parameters = {
        "classifier__n_neighbors": [3, 5, 7, 11, 15],
        "classifier__weights": ["uniform", "distance"],
        "classifier__p": [1, 2]
    }

    search = GridSearchCV(
        estimator=model,
        param_grid=parameters,
        scoring="f1_macro",
        cv=3,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    return search.best_estimator_, search.best_params_, float(search.best_score_)
