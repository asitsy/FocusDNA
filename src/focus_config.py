from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "social_media_vs_productivity.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ONTOLOGY_DIR = PROJECT_ROOT / "ontology"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET = "actual_productivity_score"
CLASS_TARGET = "productivity_class"

CLASS_NAMES = {
    0: "Low",
    1: "Medium",
    2: "High"
}

LOW_THRESHOLD = 3.5
HIGH_THRESHOLD = 6.5

BEHAVIOR_FEATURES = [
    "daily_social_media_time",
    "number_of_notifications",
    "work_hours_per_day",
    "stress_level",
    "sleep_hours",
    "screen_time_before_sleep",
    "breaks_during_work",
    "uses_focus_apps",
    "has_digital_wellbeing_enabled",
    "coffee_consumption_per_day",
    "days_feeling_burnout_per_month",
    "weekly_offline_hours",
    "job_satisfaction_score"
]

CLUSTER_FEATURES = [
    "daily_social_media_time",
    "number_of_notifications",
    "screen_time_before_sleep",
]

OPTIMIZABLE_FEATURES = {
    "daily_social_media_time": (0.0, 6.0),
    "number_of_notifications": (30, 90),
    "sleep_hours": (7.0, 9.0),
    "screen_time_before_sleep": (0.0, 3.0),
    "breaks_during_work": (1, 10),
    "weekly_offline_hours": (0.0, 40.0)
}

DEFAULT_RULE_WEIGHTS = {
    "low_sleep": 3,
    "high_stress": 3,
    "high_social_media": 2,
    "high_notifications": 1,
    "long_work": 2,
    "low_breaks": 2,
    "high_screen_time": 2,
    "low_offline_time": 1
}