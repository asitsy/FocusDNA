from rdflib import Graph, Namespace, Literal
from rdflib.namespace import RDF, RDFS, OWL, XSD

from src.focus_config import ONTOLOGY_DIR, DEFAULT_RULE_WEIGHTS
from src.knowledge.facts import UserFacts
from src.knowledge.expert_system import ExpertSystem, RULES


FD = Namespace("https://example.org/focusdna#")


FEATURE_GROUPS = {
    "DigitalHabits": [
        "daily_social_media_time",
        "number_of_notifications",
        "screen_time_before_sleep",
        "uses_focus_apps",
        "has_digital_wellbeing_enabled"
    ],
    "Lifestyle": [
        "sleep_hours",
        "stress_level",
        "coffee_consumption_per_day",
        "days_feeling_burnout_per_month",
        "weekly_offline_hours"
    ],
    "WorkHabits": [
        "work_hours_per_day",
        "breaks_during_work",
        "job_satisfaction_score"
    ]
}


BOOLEAN_FEATURES = {
    "uses_focus_apps",
    "has_digital_wellbeing_enabled"
}

INTEGER_FEATURES = {
    "number_of_notifications",
    "breaks_during_work",
    "coffee_consumption_per_day",
    "days_feeling_burnout_per_month"
}


class FocusOntology:

    def __init__(self):
        self.graph = Graph()
        self.graph.bind("fd", FD)
        self.graph.bind("owl", OWL)
        self.graph.bind("rdfs", RDFS)
        self.graph.bind("xsd", XSD)

        self.build_schema()
        self.build_rule_base()

    def add_class(self, name, parent=None):
        entity = FD[name]

        self.graph.add((entity, RDF.type, OWL.Class))
        self.graph.add((entity, RDFS.label, Literal(name)))

        if parent:
            self.graph.add(
                (entity, RDFS.subClassOf, FD[parent])
            )

    def add_object_property(self, name, domain, range_):
        prop = FD[name]

        self.graph.add(
            (prop, RDF.type, OWL.ObjectProperty)
        )
        self.graph.add((prop, RDFS.domain, FD[domain]))
        self.graph.add((prop, RDFS.range, FD[range_]))

    def add_data_property(self, name, domain, datatype):
        prop = FD[name]

        self.graph.add(
            (prop, RDF.type, OWL.DatatypeProperty)
        )
        self.graph.add((prop, RDFS.domain, FD[domain]))
        self.graph.add((prop, RDFS.range, datatype))

    def build_schema(self):
        self.graph.add(
            (FD.FocusDNA, RDF.type, OWL.Ontology)
        )

        classes = [
            "UserProfile",
            "HabitCategory",
            "ExpertRule",
            "Recommendation"
        ]

        for name in classes:
            self.add_class(name)

        for group in FEATURE_GROUPS:
            self.add_class(group, "HabitCategory")

        object_properties = [
            ("hasDigitalHabits", "UserProfile", "DigitalHabits"),
            ("hasLifestyle", "UserProfile", "Lifestyle"),
            ("hasWorkHabits", "UserProfile", "WorkHabits"),
            ("triggersRule", "UserProfile", "ExpertRule"),
            ("suggests", "ExpertRule", "Recommendation")
        ]

        for name, domain, range_ in object_properties:
            self.add_object_property(name, domain, range_)

        for group, features in FEATURE_GROUPS.items():
            for feature in features:

                if feature in BOOLEAN_FEATURES:
                    datatype = XSD.boolean
                elif feature in INTEGER_FEATURES:
                    datatype = XSD.integer
                else:
                    datatype = XSD.double

                self.add_data_property(
                    feature, group, datatype
                )

        self.add_data_property(
            "riskScore", "UserProfile", XSD.double
        )

        self.add_data_property(
            "riskLevel", "UserProfile", XSD.string
        )

        self.add_data_property(
            "ruleWeight", "ExpertRule", XSD.integer
        )

        self.add_data_property(
            "description", "Recommendation", XSD.string
        )

    def build_rule_base(self):
        for name, recommendation in RULES.items():

            rule = FD[name]
            advice = FD[f"{name}_recommendation"]

            self.graph.add(
                (rule, RDF.type, FD.ExpertRule)
            )

            self.graph.add(
                (rule, RDFS.label, Literal(name))
            )

            self.graph.add((
                rule,
                FD.ruleWeight,
                Literal(
                    DEFAULT_RULE_WEIGHTS[name],
                    datatype=XSD.integer
                )
            ))

            self.graph.add(
                (advice, RDF.type, FD.Recommendation)
            )

            self.graph.add((
                advice,
                FD.description,
                Literal(recommendation, datatype=XSD.string)
            ))

            self.graph.add((rule, FD.suggests, advice))

    def add_user(self, user: UserFacts, user_id="user_001"):
        profile = FD[user_id]

        self.graph.remove((profile, None, None))

        self.graph.add(
            (profile, RDF.type, FD.UserProfile)
        )

        values = user.to_dict()

        for group, features in FEATURE_GROUPS.items():
            node = FD[f"{user_id}_{group}"]

            self.graph.remove((node, None, None))

            self.graph.add(
                (node, RDF.type, FD[group])
            )

            self.graph.add((
                profile,
                FD[f"has{group}"],
                node
            ))

            for feature in features:
                self.graph.add((
                    node,
                    FD[feature],
                    Literal(values[feature])
                ))

        result = ExpertSystem().evaluate(user)

        self.graph.add((
            profile,
            FD.riskScore,
            Literal(result["risk_score"])
        ))

        self.graph.add((
            profile,
            FD.riskLevel,
            Literal(result["risk_level"])
        ))

        for rule in result["triggered_rules"]:
            self.graph.add((
                profile,
                FD.triggersRule,
                FD[rule["rule"]]
            ))

        return profile

    def get_recommendations(self, user_id="user_001"):
        query = """
        PREFIX fd: <https://example.org/focusdna#>

        SELECT ?rule ?weight ?recommendation
        WHERE {
            ?user fd:triggersRule ?rule .

            ?rule fd:ruleWeight ?weight ;
                  fd:suggests ?advice .

            ?advice fd:description ?recommendation .
        }
        ORDER BY DESC(?weight) ?rule
        """

        results = self.graph.query(
            query,
            initBindings={"user": FD[user_id]}
        )

        return [
            {
                "rule": str(row.rule).split("#")[-1],
                "weight": int(row.weight),
                "recommendation": str(row.recommendation)
            }
            for row in results
        ]

    def export(self, directory=ONTOLOGY_DIR):
        directory.mkdir(parents=True, exist_ok=True)

        self.graph.serialize(
            destination=str(directory / "focusdna.ttl"),
            format="turtle"
        )

        self.graph.serialize(
            destination=str(directory / "focusdna.owl"),
            format="xml"
        )

    def statistics(self):
        return {
            "triples": len(self.graph),
            "classes": len(set(
                self.graph.subjects(RDF.type, OWL.Class)
            )),
            "object_properties": len(set(
                self.graph.subjects(
                    RDF.type, OWL.ObjectProperty
                )
            )),
            "datatype_properties": len(set(
                self.graph.subjects(
                    RDF.type, OWL.DatatypeProperty
                )
            ))
        }


if __name__ == "__main__":
    ontology = FocusOntology()
    ontology.export()

    print("FocusDNA ontology generated successfully.")

    for key, value in ontology.statistics().items():
        print(f"{key}: {value}")
