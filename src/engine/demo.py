from pprint import pprint

from src.engine.hybrid_engine import FocusDNAEngine
from src.knowledge.facts import UserFacts


def main():
    engine = FocusDNAEngine()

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

    print("\nFOCUSDNA - HYBRID AI ANALYSIS\n")

    result = engine.analyze(user)

    pprint(result)

    print("\nSELECTED MODEL:")
    print(engine.get_best_model_name())

    print("\nRUNNING OPTIMIZATION...")

    optimization = engine.optimize(
        user,
        population_size=20,
        generations=5
    )

    print("\nBEFORE:")
    pprint(optimization["before"])

    print("\nAFTER:")
    pprint(optimization["after"])


if __name__ == "__main__":
    main()
