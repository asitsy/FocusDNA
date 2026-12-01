from dataclasses import replace

import numpy as np
import pandas as pd

from src.focus_config import BEHAVIOR_FEATURES
from src.knowledge.expert_system import ExpertSystem


GENES = {
    "daily_social_media_time": (0.0, 18.0),
    "number_of_notifications": (30, 90),
    "sleep_hours": (3.0, 10.0),
    "screen_time_before_sleep": (0.0, 3.0),
    "breaks_during_work": (0, 10),
    "weekly_offline_hours": (0.0, 41.0)
}

INTEGER_GENES = {
    "number_of_notifications",
    "breaks_during_work"
}


def decode_individual(individual, original_user):
    changes = {}

    for name, value in zip(GENES, individual):
        lower, upper = GENES[name]
        value = float(np.clip(value, lower, upper))

        if name in INTEGER_GENES:
            value = int(round(value))
        else:
            value = round(value, 2)

        changes[name] = value

    return replace(original_user, **changes)


def user_to_dataframe(user):
    return pd.DataFrame(
        [user.to_dict()]
    )[BEHAVIOR_FEATURES].astype(float)


def productivity_score(model, user):
    X = user_to_dataframe(user)

    probabilities = model.predict_proba(X)[0]

    classes = model.classes_.astype(float)

    return float(
        np.dot(probabilities, classes) / 2
    )


def change_penalty(original_user, candidate_user):
    differences = []

    for name, bounds in GENES.items():
        lower, upper = bounds

        original = getattr(original_user, name)
        candidate = getattr(candidate_user, name)

        difference = abs(candidate - original)

        differences.append(
            difference / (upper - lower)
        )

    return float(np.mean(differences))


def evaluate_profile(user, original_user, model):
    productivity = productivity_score(model, user)

    expert_result = ExpertSystem().evaluate(user)

    risk = expert_result["risk_score"] / 100

    penalty = change_penalty(
        original_user, user
    )

    fitness = (
        0.6 * productivity
        + 0.3 * (1 - risk)
        - 0.1 * penalty
    )

    return {
        "fitness": float(fitness),
        "productivity_score": productivity,
        "risk_score": expert_result["risk_score"],
        "change_penalty": penalty
    }


def evaluate_individual(individual, original_user, model):
    candidate = decode_individual(
        individual, original_user
    )

    result = evaluate_profile(
        candidate, original_user, model
    )

    return (result["fitness"],)
