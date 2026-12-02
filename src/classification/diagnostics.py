"""Exploratory comparison on the existing classification split."""
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from src.focus_config import REPORTS_DIR, RANDOM_STATE
from src.focus_preprocessing import prepare_classification_data


def main():
    X_train, X_test, y_train, y_test = prepare_classification_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    groups = {
        "all_13": list(X_train.columns),
        "job_satisfaction_only": ["job_satisfaction_score"],
        "without_job_satisfaction": [c for c in X_train if c != "job_satisfaction_score"],
    }
    rows = []
    for group, cols in groups.items():
        for depth, leaf, criterion in [(3, 5, "entropy"), (2, 100, "gini"), (4, 50, "entropy"), (5, 100, "gini")]:
            model = make_pipeline(SimpleImputer(strategy="median"), DecisionTreeClassifier(
                max_depth=depth, min_samples_leaf=leaf, criterion=criterion, random_state=RANDOM_STATE))
            scores = cross_validate(model, X_train[cols], y_train, cv=cv, scoring="f1_macro")
            model.fit(X_train[cols], y_train)
            pred = model.predict(X_test[cols])
            rows.append(dict(features=group, depth=depth, min_samples_leaf=leaf, criterion=criterion,
                             cv_f1_macro=scores["test_score"].mean(),
                             test_f1_macro=f1_score(y_test, pred, average="macro"),
                             test_accuracy=accuracy_score(y_test, pred),
                             used_features=int((model[-1].feature_importances_ > 0).sum())))
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    pred = dummy.predict(X_test)
    rows.append(dict(features="dummy", cv_f1_macro=cross_validate(dummy, X_train, y_train, cv=cv, scoring="f1_macro")["test_score"].mean(), test_f1_macro=f1_score(y_test, pred, average="macro"), test_accuracy=accuracy_score(y_test,pred), used_features=0))
    report = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORTS_DIR / "tree_ablation.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
