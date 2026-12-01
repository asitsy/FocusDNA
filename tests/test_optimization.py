import joblib
import pytest

from src.focus_config import ARTIFACTS_DIR
from src.knowledge.facts import UserFacts

from src.optimization.fitness import (
    GENES,
    decode_individual,
    change_penalty,
    evaluate_profile
)

from src.optimization.genetic_algorithm import (
    optimize_profile
)


@pytest.fixture
def user():
    return UserFacts(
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


@pytest.fixture
def model():
    return joblib.load(
        ARTIFACTS_DIR / "decision_tree_model.joblib"
    )


def test_decode_individual(user):
    individual = [2.5, 45, 7.5, 0.5, 5, 12]

    candidate = decode_individual(
        individual, user
    )

    assert candidate.sleep_hours == 7.5
    assert candidate.number_of_notifications == 45

    assert candidate.stress_level == user.stress_level


def test_gene_bounds(user):
    individual = [-10, 200, 30, -5, 50, 100]

    candidate = decode_individual(
        individual, user
    )

    for name, bounds in GENES.items():
        lower, upper = bounds

        assert lower <= getattr(
            candidate, name
        ) <= upper


def test_change_penalty(user):
    assert change_penalty(user, user) == 0


def test_fitness(user, model):
    result = evaluate_profile(
        user, user, model
    )

    assert 0 <= result["productivity_score"] <= 1
    assert 0 <= result["risk_score"] <= 100
    assert -0.1 <= result["fitness"] <= 0.9


def test_genetic_optimization(user, model):
    result = optimize_profile(
        user,
        model,
        population_size=20,
        generations=5
    )

    assert (
        result["after"]["fitness"]
        >= result["before"]["fitness"] - 1e-9
    )

    assert len(result["changes"]) == 6
    assert len(result["history"]) == 6


def test_original_profile_unchanged(user, model):
    original = user.to_dict()

    optimize_profile(
        user,
        model,
        population_size=10,
        generations=2
    )

    assert user.to_dict() == original
