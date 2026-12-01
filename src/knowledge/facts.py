from dataclasses import dataclass, asdict


@dataclass
class UserFacts:
    daily_social_media_time: float
    number_of_notifications: int
    work_hours_per_day: float
    stress_level: float
    sleep_hours: float
    screen_time_before_sleep: float
    breaks_during_work: int
    uses_focus_apps: bool
    has_digital_wellbeing_enabled: bool
    coffee_consumption_per_day: int
    days_feeling_burnout_per_month: int
    weekly_offline_hours: float
    job_satisfaction_score: float

    def to_dict(self):
        return asdict(self)

    def derive_facts(self):
        return {
            "low_sleep": self.sleep_hours < 7,
            "high_stress": self.stress_level >= 8,
            "high_social_media": self.daily_social_media_time >= 4,
            "high_notifications": self.number_of_notifications >= 65,
            "long_work": self.work_hours_per_day >= 9,
            "low_breaks": self.breaks_during_work < 3,
            "high_screen_time": self.screen_time_before_sleep >= 1.5,
            "low_offline_time": self.weekly_offline_hours < 5
        }