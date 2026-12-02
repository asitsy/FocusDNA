import json
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

from sklearn.tree import plot_tree, export_text
from sklearn.dummy import DummyClassifier

from src.focus_config import (
    ARTIFACTS_DIR,
    REPORTS_DIR,
    BEHAVIOR_FEATURES
)

from src.focus_preprocessing import prepare_classification_data
from src.classification.knn import train_knn
from src.classification.decision_tree import train_decision_tree


LABELS = [0, 1, 2]
CLASS_NAMES = ["Low", "Medium", "High"]


def evaluate(model, X_test, y_test, name):
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision_macro": float(
            precision_score(
                y_test, predictions,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_test, predictions,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_test, predictions,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        )
    }

    report = classification_report(
        y_test,
        predictions,
        labels=LABELS,
        target_names=CLASS_NAMES,
        zero_division=0
    )

    print(f"\n{name.upper()} RESULTS")
    print(report)

    (REPORTS_DIR / f"{name}_report.txt").write_text(
        report, encoding="utf-8"
    )

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=LABELS,
        display_labels=CLASS_NAMES,
        cmap="Purples"
    )

    plt.title(f"{name.upper()} Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / f"{name}_confusion_matrix.png",
        dpi=200
    )

    plt.close()

    return metrics


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = (
        prepare_classification_data()
    )

    results = {}

    print("Training KNN...", flush=True)

    knn, knn_params, knn_cv = train_knn(X_train, y_train)

    joblib.dump(
        knn,
        ARTIFACTS_DIR / "knn_model.joblib"
    )

    results["knn"] = evaluate(
        knn, X_test, y_test, "knn"
    )

    results["knn"]["best_params"] = knn_params
    results["knn"]["cv_f1_macro"] = knn_cv

    print("\nTraining Decision Tree...", flush=True)

    tree, tree_params, tree_cv = train_decision_tree(
        X_train, y_train
    )

    joblib.dump(
        tree,
        ARTIFACTS_DIR / "decision_tree_model.joblib"
    )

    results["decision_tree"] = evaluate(
        tree, X_test, y_test, "decision_tree"
    )

    results["decision_tree"]["best_params"] = tree_params
    results["decision_tree"]["cv_f1_macro"] = tree_cv

    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    results["dummy"] = evaluate(dummy, X_test, y_test, "dummy")

    classifier = tree.named_steps["classifier"]

    importance = pd.Series(
        classifier.feature_importances_,
        index=BEHAVIOR_FEATURES
    ).sort_values()

    importance.to_csv(
        REPORTS_DIR / "feature_importance.csv"
    )

    importance.plot(
        kind="barh",
        figsize=(10, 7),
        color="#9d8acb"
    )

    plt.title("Decision Tree Feature Importance")
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "feature_importance.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(22, 10))

    plot_tree(
        classifier,
        feature_names=BEHAVIOR_FEATURES,
        class_names=CLASS_NAMES,
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8
    )

    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "decision_tree.png",
        dpi=200
    )

    plt.close()

    rules = export_text(
        classifier,
        feature_names=BEHAVIOR_FEATURES
    )

    (REPORTS_DIR / "decision_tree_rules.txt").write_text(
        rules, encoding="utf-8"
    )

    with open(
        REPORTS_DIR / "classification_metrics.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nFINAL MODEL COMPARISON:")
    print(json.dumps(results, indent=4))


if __name__ == "__main__":
    main()
