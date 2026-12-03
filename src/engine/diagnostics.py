"""Interpret the current cluster profiles and stored experiment results."""

import pandas as pd


DIGITAL_LABELS = {
    "daily_social_media_time": "Social Media-Heavy Users",
    "number_of_notifications": "Notification-Heavy Users",
    "screen_time_before_sleep": "Evening Screen Users",
}


def describe_cluster_names(profiles):
    """Use relative group means, not arbitrary K-Means label numbers."""
    names = {int(i): f"Digital profile {i}" for i in profiles.index}
    if len(profiles) != 4 or not set(DIGITAL_LABELS).issubset(profiles.columns):
        return names
    means = profiles[list(DIGITAL_LABELS)]
    if means.isna().any().any():
        return names
    winners = {feature: int(means[feature].idxmax()) for feature in DIGITAL_LABELS}
    if len(set(winners.values())) != 3:
        return names
    remaining = next(i for i in names if i not in winners.values())
    if not all(means.loc[remaining, f] <= means[f].median() for f in DIGITAL_LABELS):
        return names
    for feature, cluster in winners.items():
        names[cluster] = DIGITAL_LABELS[feature]
    names[remaining] = "Low Digital Exposure"
    return names


def best_ablation_rows(table):
    """Choose one configuration per feature set by training CV, not test score."""
    selected = table.loc[table.groupby("features")["cv_f1_macro"].idxmax()].copy()
    order = ["all_13", "job_satisfaction_only", "without_job_satisfaction", "dummy"]
    labels = ["All 13 features", "Job satisfaction only", "Without job satisfaction", "Dummy baseline"]
    selected = selected.set_index("features").reindex(order).dropna(subset=["cv_f1_macro"])
    selected = selected.rename(index=dict(zip(order, labels))).reset_index()
    return selected
