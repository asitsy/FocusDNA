import pytest

from src.engine.hybrid_engine import FocusDNAEngine
from src.knowledge.facts import UserFacts


@pytest.fixture(scope="module")
def engine():
    return FocusDNAEngine()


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


def test_engine_initialization(engine):
    assert engine.knn is not None
    assert engine.decision_tree is not None
    assert engine.kmeans is not None
    assert engine.pca is not None


def test_input_preparation(engine, user):
    X = engine.prepare_input(user)

    assert len(X) == 1
    assert not X.isna().any().any()


def test_classification(engine, user):
    result = engine.classify(user)

    assert result["selected_model"] in [
        "knn", "decision_tree"
    ]

    assert result["final_prediction"]["class_id"] in [
        0, 1, 2
    ]


def test_probabilities(engine, user):
    result = engine.classify(user)

    for name in ["knn", "decision_tree"]:
        probabilities = result[name]["probabilities"]

        assert sum(probabilities.values()) == pytest.approx(1)


def test_clustering(engine, user):
    result = engine.identify_cluster(user)

    assert result["cluster_id"] >= 0
    assert "PC1" in result["pca_coordinates"]
    assert "PC2" in result["pca_coordinates"]


def test_complete_analysis(engine, user):
    result = engine.analyze(user)

    assert "user_profile" in result
    assert "expert_analysis" in result
    assert "classification" in result
    assert "clustering" in result


def test_optimization(engine, user):
    result = engine.optimize(
        user,
        population_size=10,
        generations=2
    )

    assert result["after"]["fitness"] >= (
        result["before"]["fitness"] - 1e-9
    )
