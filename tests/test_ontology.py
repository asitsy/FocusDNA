from rdflib import Graph
from rdflib.namespace import RDF, OWL

from src.knowledge.ontology import FocusOntology, FD
from src.knowledge.facts import UserFacts


def create_user():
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


def test_ontology_schema():
    ontology = FocusOntology()

    assert (
        FD.UserProfile, RDF.type, OWL.Class
    ) in ontology.graph

    assert ontology.statistics()["classes"] == 7


def test_object_properties():
    ontology = FocusOntology()

    assert (
        FD.triggersRule,
        RDF.type,
        OWL.ObjectProperty
    ) in ontology.graph


def test_add_user():
    ontology = FocusOntology()
    profile = ontology.add_user(create_user())

    assert (
        profile, RDF.type, FD.UserProfile
    ) in ontology.graph

    assert (
        profile, FD.triggersRule, FD.low_sleep
    ) in ontology.graph


def test_sparql_recommendations():
    ontology = FocusOntology()
    ontology.add_user(create_user())

    results = ontology.get_recommendations()

    assert len(results) == 7

    assert any(
        item["rule"] == "low_sleep"
        for item in results
    )


def test_update_user():
    ontology = FocusOntology()
    user = create_user()

    ontology.add_user(user)

    user.sleep_hours = 8
    ontology.add_user(user)

    results = ontology.get_recommendations()

    assert not any(
        item["rule"] == "low_sleep"
        for item in results
    )


def test_export(tmp_path):
    ontology = FocusOntology()
    ontology.export(tmp_path)

    assert (tmp_path / "focusdna.ttl").exists()
    assert (tmp_path / "focusdna.owl").exists()

    loaded_graph = Graph()

    loaded_graph.parse(
        str(tmp_path / "focusdna.ttl"),
        format="turtle"
    )

    assert len(loaded_graph) == len(ontology.graph)
