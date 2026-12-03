import json

import joblib
import numpy as np
import pandas as pd

from src.focus_config import (
    ARTIFACTS_DIR,
    REPORTS_DIR,
    BEHAVIOR_FEATURES
)

from src.engine.diagnostics import describe_cluster_names
from src.knowledge.expert_system import ExpertSystem
from src.optimization.genetic_algorithm import optimize_profile


CLASS_NAMES = {
    0: "Low",
    1: "Medium",
    2: "High"
}


class FocusDNAEngine:

    def __init__(self):
        self.knn = joblib.load(
            ARTIFACTS_DIR / "knn_model.joblib"
        )

        self.decision_tree = joblib.load(
            ARTIFACTS_DIR / "decision_tree_model.joblib"
        )

        self.kmeans = joblib.load(
            ARTIFACTS_DIR / "kmeans_model.joblib"
        )

        self.pca = joblib.load(
            ARTIFACTS_DIR / "clustering_pca.joblib"
        )

        self.expert_system = ExpertSystem()

        self.cluster_profiles = pd.read_csv(
            REPORTS_DIR / "cluster_profiles.csv",
            index_col="cluster"
        )

        self.cluster_names = describe_cluster_names(self.cluster_profiles)

        with open(
            REPORTS_DIR / "classification_metrics.json"
        ) as file:
            self.metrics = json.load(file)

    def prepare_input(self, user):
        return pd.DataFrame(
            [user.to_dict()]
        )[BEHAVIOR_FEATURES].astype(float)

    def predict_productivity(self, model, X):
        prediction = int(model.predict(X)[0])
        probabilities = model.predict_proba(X)[0]

        return {
            "class_id": prediction,
            "class_name": CLASS_NAMES[prediction],
            "confidence": float(np.max(probabilities)),
            "probabilities": {
                CLASS_NAMES[int(label)]: float(probability)
                for label, probability in zip(
                    model.classes_, probabilities
                )
            }
        }

    def get_best_model_name(self):
        return max(
            ["knn", "decision_tree"],
            key=lambda name: self.metrics[name]["cv_f1_macro"]
        )

    def classify(self, user):
        X = self.prepare_input(user)

        knn_result = self.predict_productivity(
            self.knn, X
        )

        tree_result = self.predict_productivity(
            self.decision_tree, X
        )

        best_model = self.get_best_model_name()

        results = {
            "knn": knn_result,
            "decision_tree": tree_result
        }

        return {
            **results,
            "selected_model": best_model,
            "final_prediction": results[best_model],
            "models_agree": (
                knn_result["class_id"]
                == tree_result["class_id"]
            )
        }

    def identify_cluster(self, user):
        X = self.prepare_input(user)[list(self.kmeans.feature_names_in_)]

        cluster = int(self.kmeans.predict(X)[0])

        transformed = self.kmeans.named_steps[
            "preprocessing"
        ].transform(X)

        coordinates = self.pca.transform(
            transformed
        )[0]

        profile = self.cluster_profiles.loc[
            cluster
        ].to_dict()

        return {
            "cluster_id": cluster,
            "cluster_name": self.cluster_names[cluster],
            "profile": profile,
            "pca_coordinates": {
                "PC1": float(coordinates[0]),
                "PC2": float(coordinates[1])
            }
        }

    def analyze(self, user):
        return {
            "user_profile": user.to_dict(),
            "expert_analysis": self.expert_system.evaluate(user),
            "classification": self.classify(user),
            "clustering": self.identify_cluster(user)
        }

    def optimize(
        self,
        user,
        population_size=80,
        generations=40
    ):
        model = (
            self.knn
            if self.get_best_model_name() == "knn"
            else self.decision_tree
        )

        return optimize_profile(
            user,
            model,
            population_size=population_size,
            generations=generations
        )
