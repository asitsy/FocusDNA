from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from src.focus_config import RANDOM_STATE
from src.focus_preprocessing import create_preprocessor


def create_tree_model():
    return Pipeline([
        ("preprocessing", create_preprocessor(scale=False)),
        ("classifier", DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ))
    ])


def train_decision_tree(X_train, y_train):
    model = create_tree_model()

    parameters = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 5, 8, 12],
        "classifier__min_samples_leaf": [5, 10, 20]
    }

    search = GridSearchCV(
        estimator=model,
        param_grid=parameters,
        scoring="f1_macro",
        cv=3,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    return search.best_estimator_, search.best_params_
