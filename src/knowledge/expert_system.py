from src.focus_config import DEFAULT_RULE_WEIGHTS
from src.knowledge.facts import UserFacts


RULES = {
    "low_sleep": "Consider allowing more time for sleep.",
    "high_stress": "Review your workload and stress factors.",
    "high_social_media": "Consider reducing social media time.",
    "high_notifications": "Reduce unnecessary notifications.",
    "long_work": "Review your daily working schedule.",
    "low_breaks": "Introduce regular breaks during work.",
    "high_screen_time": "Reduce screen time before sleep.",
    "low_offline_time": "Schedule more offline activities."
}


class ExpertSystem:

    def __init__(self, weights=None):
        self.weights = (
            DEFAULT_RULE_WEIGHTS.copy()
            if weights is None
            else weights.copy()
        )

    def evaluate(self, user: UserFacts):
        facts = user.derive_facts()
        triggered_rules = []
        recommendations = []
        raw_score = 0

        for fact, active in facts.items():
            if active:
                weight = self.weights.get(fact, 0)
                raw_score += weight

                triggered_rules.append({
                    "rule": fact,
                    "weight": weight,
                    "recommendation": RULES[fact]
                })

                recommendations.append(RULES[fact])

        max_score = sum(self.weights.values())

        risk_score = (
            round(raw_score / max_score * 100, 2)
            if max_score > 0 else 0
        )

        if risk_score >= 60:
            risk_level = "High"
        elif risk_score >= 30:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        if not recommendations:
            recommendations.append(
                "No predefined risk rules were triggered."
            )

        return {
            "facts": facts,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "triggered_rules": triggered_rules,
            "recommendations": recommendations
        }
