from src.knowledge.facts import UserFacts
from src.knowledge.expert_system import ExpertSystem


def create_test_user():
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


def test_knowledge_representation():
    user = create_test_user()
    facts = user.derive_facts()

    assert facts["low_sleep"] is True
    assert facts["high_stress"] is True
    assert facts["high_social_media"] is True
    assert facts["low_offline_time"] is False


def test_expert_system():
    user = create_test_user()
    result = ExpertSystem().evaluate(user)

    assert result["risk_level"] == "High"
    assert result["risk_score"] == 93.75
    assert len(result["recommendations"]) > 0


def test_risk_score_range():
    user = create_test_user()
    result = ExpertSystem().evaluate(user)

    assert 0 <= result["risk_score"] <= 100


def test_no_triggered_rules():
    user = create_test_user()

    user.sleep_hours = 8
    user.stress_level = 3
    user.daily_social_media_time = 1
    user.number_of_notifications = 40
    user.work_hours_per_day = 7
    user.breaks_during_work = 5
    user.screen_time_before_sleep = 0.5
    user.weekly_offline_hours = 15

    result = ExpertSystem().evaluate(user)

    assert result["risk_level"] == "Low"
    assert result["risk_score"] == 0
    assert len(result["triggered_rules"]) == 0
