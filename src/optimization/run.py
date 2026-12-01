import json
import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.focus_config import (
    ARTIFACTS_DIR,
    REPORTS_DIR
)

from src.knowledge.facts import UserFacts
from src.optimization.genetic_algorithm import optimize_profile


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model = joblib.load(
        ARTIFACTS_DIR / "decision_tree_model.joblib"
    )

    user = UserFacts(
        daily_social_media_time=4.5,
        number_of_notifications=70,
        work_hours_per_day=9,
        stress_level=8,
        sleep_hours=5.5,
        screen_time_before_sleep=2,
        breaks_during_work=2,
        uses_focus_apps=False,
        has_digital_wellbeing_enabled=False,
        coffee_consumption_per_day=3,
        days_feeling_burnout_per_month=15,
        weekly_offline_hours=8,
        job_satisfaction_score=5
    )

    print("Running genetic optimization...", flush=True)

    result = optimize_profile(user, model)

    print("\nBEFORE OPTIMIZATION:")
    print(json.dumps(result["before"], indent=4))

    print("\nAFTER OPTIMIZATION:")
    print(json.dumps(result["after"], indent=4))

    changes = pd.DataFrame(result["changes"])

    print("\nBEHAVIORAL CHANGES:")
    print(changes.to_string(index=False))

    changes.to_csv(
        REPORTS_DIR / "optimization_changes.csv",
        index=False
    )

    history = pd.DataFrame(result["history"])

    history.to_csv(
        REPORTS_DIR / "genetic_history.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        history["generation"],
        history["maximum"],
        label="Best fitness",
        color="#9275c1"
    )

    plt.plot(
        history["generation"],
        history["average"],
        label="Average fitness",
        color="#69aa93"
    )

    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.title("Genetic Algorithm Convergence")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "genetic_convergence.png",
        dpi=200
    )

    plt.close()

    with open(
        REPORTS_DIR / "optimization_result.json",
        "w"
    ) as file:
        json.dump(result, file, indent=4)

    print("\nOptimization completed successfully.")


if __name__ == "__main__":
    main()
