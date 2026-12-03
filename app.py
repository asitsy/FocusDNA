import json
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx

from src.focus_config import REPORTS_DIR
from src.knowledge.facts import UserFacts
from src.knowledge.ontology import FocusOntology
from src.engine.hybrid_engine import FocusDNAEngine
from src.engine.diagnostics import best_ablation_rows


st.set_page_config(
    page_title="FocusDNA",
    page_icon="🧬",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        padding: 18px;
        border: 1px solid #E5DFEF;
        border-radius: 14px;
    }

    h1, h2, h3 {
        color: #28243D;
        letter-spacing: -0.5px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_engine():
    return FocusDNAEngine()


@st.cache_data
def load_projection():
    return pd.read_csv(
        REPORTS_DIR / "cluster_projection.csv"
    )


def feature_label(name):
    return name.replace("_", " ").capitalize()


try:
    engine = load_engine()

except FileNotFoundError as error:
    st.error(f"Required model or report is missing: {error}")

    st.code(
        "python -m src.classification.train\n"
        "python -m src.clustering.train"
    )

    st.stop()


# Sidebar

st.sidebar.title("FocusDNA")
st.sidebar.caption("Personal Intelligence System")

with st.sidebar.form("behavioral_profile"):

    st.subheader("Digital habits")

    social = st.slider(
        "Daily social media hours",
        0.0, 18.0, 4.5, 0.5
    )

    notifications = st.slider(
        "Daily notifications", 30, 90, 70
    )

    screen = st.slider(
        "Screen time before sleep",
        0.0, 3.0, 2.0, 0.25
    )

    focus_apps = st.checkbox("Uses focus apps")
    wellbeing = st.checkbox("Digital wellbeing enabled")

    st.subheader("Lifestyle")

    sleep = st.slider(
        "Sleep hours", 3.0, 10.0, 5.5, 0.5
    )

    stress = st.slider(
        "Stress level", 1, 10, 8
    )

    coffee = st.slider(
        "Daily coffee consumption", 0, 10, 3
    )

    burnout = st.slider(
        "Self-reported burnout days per month",
        0, 31, 15
    )

    offline = st.slider(
        "Weekly offline hours",
        0.0, 41.0, 8.0
    )

    st.subheader("Work habits")

    work = st.slider(
        "Daily working hours",
        0.0, 12.0, 9.0, 0.5
    )

    breaks = st.slider(
        "Daily work breaks", 0, 10, 2
    )

    satisfaction = st.slider(
        "Job satisfaction",
        0.0, 10.0, 5.0
    )

    submitted = st.form_submit_button(
        "Analyze my profile",
        type="primary"
    )


if submitted or "profile" not in st.session_state:

    st.session_state.profile = UserFacts(
        daily_social_media_time=social,
        number_of_notifications=notifications,
        work_hours_per_day=work,
        stress_level=stress,
        sleep_hours=sleep,
        screen_time_before_sleep=screen,
        breaks_during_work=breaks,
        uses_focus_apps=focus_apps,
        has_digital_wellbeing_enabled=wellbeing,
        coffee_consumption_per_day=coffee,
        days_feeling_burnout_per_month=burnout,
        weekly_offline_hours=offline,
        job_satisfaction_score=satisfaction
    )

    st.session_state.pop("optimization", None)


user = st.session_state.profile

result = engine.analyze(user)

expert = result["expert_analysis"]
classification = result["classification"]
clustering = result["clustering"]
prediction = classification["final_prediction"]


# Header

st.title("FocusDNA")
st.caption(
    "Decode your digital behavior. "
    "Explore your productivity potential."
)

st.divider()

overview, analysis, knowledge, clusters, optimization, models, diagnostics = st.tabs([
    "Overview",
    "Analysis",
    "Knowledge",
    "Clusters",
    "Optimization",
    "Models",
    "Diagnostics"
])


# Overview

with overview:

    st.header("Your behavioral profile")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Productivity class",
        prediction["class_name"]
    )

    c2.metric(
        "Behavioral risk index",
        f"{expert['risk_score']:.1f}/100"
    )

    c3.metric(
        "Digital activity cluster",
        clustering["cluster_name"]
    )

    c4.metric(
        "Model confidence",
        f"{prediction['confidence'] * 100:.1f}%"
    )

    st.caption(
        "Model confidence is the predicted class probability, "
        "not a guarantee of prediction accuracy."
    )

    left, right = st.columns([1.2, 1])

    with left:

        st.subheader("Behavioral fingerprint")

        categories = [
            "Sleep duration",
            "Low digital load",
            "Low stress",
            "Work breaks",
            "Offline time",
            "Job satisfaction"
        ]

        values = [
            user.sleep_hours / 10 * 100,
            (1 - user.daily_social_media_time / 18) * 100,
            (10 - user.stress_level) / 9 * 100,
            user.breaks_during_work / 10 * 100,
            user.weekly_offline_hours / 41 * 100,
            user.job_satisfaction_score / 10 * 100
        ]

        fig = go.Figure()

        fig.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name="Your profile",
            line=dict(color="#9275C1")
        ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            showlegend=False,
            height=450,
            margin=dict(l=65, r=65, t=30, b=30)
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Normalized feature visualization, "
            "not a validated wellbeing score."
        )

    with right:

        st.subheader("Personalized suggestions")

        for recommendation in expert["recommendations"]:
            st.info(recommendation)


# Analysis

with analysis:

    st.header("Intelligent analysis")

    st.subheader("Classification comparison")

    c1, c2 = st.columns(2)

    c1.metric(
        "K-Nearest Neighbors",
        classification["knn"]["class_name"]
    )

    c2.metric(
        "Decision Tree",
        classification["decision_tree"]["class_name"]
    )

    probabilities = pd.DataFrame({
        "Class": ["Low", "Medium", "High"],
        "KNN": [
            classification["knn"]["probabilities"][name]
            for name in ["Low", "Medium", "High"]
        ],
        "Decision Tree": [
            classification["decision_tree"]["probabilities"][name]
            for name in ["Low", "Medium", "High"]
        ]
    })

    fig = px.bar(
        probabilities,
        x="Class",
        y=["KNN", "Decision Tree"],
        barmode="group",
        color_discrete_sequence=["#9275C1", "#80B5A2"]
    )

    fig.update_layout(
        yaxis_title="Predicted probability",
        legend_title="Algorithm"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.write(
        "Selected model:",
        classification["selected_model"]
    )

    if classification["models_agree"]:
        st.success("Both classifiers agree on the class.")
    else:
        st.warning("The classifiers disagree on the class.")

    st.subheader("Expert System")

    st.progress(expert["risk_score"] / 100)

    st.write("Triggered rules:", len(expert["triggered_rules"]))

    if expert["triggered_rules"]:

        st.dataframe(
            pd.DataFrame(expert["triggered_rules"]),
            hide_index=True,
            use_container_width=True
        )

    else:
        st.success("No predefined rules were triggered.")

    with st.expander("Raw facts"):
        st.json(user.to_dict())

    with st.expander("Derived facts"):
        st.json(expert["facts"])


# Knowledge

with knowledge:

    st.header("Semantic knowledge graph")

    ontology = FocusOntology()
    ontology.add_user(user)

    stats = ontology.statistics()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("RDF triples", stats["triples"])
    c2.metric("OWL classes", stats["classes"])
    c3.metric("Object properties", stats["object_properties"])
    c4.metric("Datatype properties", stats["datatype_properties"])

    recommendations = ontology.get_recommendations()

    graph = nx.DiGraph()
    graph.add_node("User profile", kind="profile")

    for item in recommendations:

        rule = item["rule"]
        advice = f"{rule}_recommendation"

        graph.add_node(rule, kind="rule")
        graph.add_node(advice, kind="advice")

        graph.add_edge("User profile", rule)
        graph.add_edge(rule, advice)

    positions = nx.spring_layout(
        graph,
        seed=42
    )

    edge_x, edge_y = [], []

    for source, target in graph.edges():

        x0, y0 = positions[source]
        x1, y1 = positions[target]

        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edges = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=1.5, color="#C7B8DD"),
        hoverinfo="none"
    )

    colors = {
        "profile": "#28243D",
        "rule": "#9275C1",
        "advice": "#80B5A2"
    }

    nodes = go.Scatter(
        x=[positions[node][0] for node in graph.nodes()],
        y=[positions[node][1] for node in graph.nodes()],
        mode="markers+text",
        text=[
            "Advice" if node.endswith("_recommendation")
            else feature_label(node)
            for node in graph.nodes()
        ],
        textposition="top center",
        hovertext=list(graph.nodes()),
        hoverinfo="text",
        marker=dict(
            size=24,
            color=[
                colors[graph.nodes[node]["kind"]]
                for node in graph.nodes()
            ],
            line=dict(width=1, color="white")
        )
    )

    fig = go.Figure(data=[edges, nodes])

    fig.update_layout(
        height=550,
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=20, r=20, t=30, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Visualization of active user-rule-recommendation "
        "relationships retrieved from the ontology."
    )

    st.subheader("SPARQL query results")

    if recommendations:
        st.dataframe(
            pd.DataFrame(recommendations),
            hide_index=True,
            use_container_width=True
        )
    else:
        st.info("No active recommendations.")

    with st.expander("SPARQL query"):

        st.code("""
PREFIX fd: <https://example.org/focusdna#>

SELECT ?rule ?weight ?recommendation
WHERE {
    fd:user_001 fd:triggersRule ?rule .
    ?rule fd:ruleWeight ?weight ;
          fd:suggests ?advice .
    ?advice fd:description ?recommendation .
}
ORDER BY DESC(?weight)
        """, language="sparql")

    st.download_button(
        "Download knowledge graph (.ttl)",
        data=ontology.graph.serialize(format="turtle"),
        file_name="focusdna_profile.ttl",
        mime="text/turtle"
    )


# Clusters

with clusters:

    st.header("Digital activity profiles")
    st.caption("Clustering uses social media time, daily notifications and screen time before sleep.")

    projection = load_projection().copy()

    projection["Digital profile"] = projection["cluster"].map(engine.cluster_names)
    projection["Digital profile"] = projection["Digital profile"].fillna(
        projection["cluster"].astype(str)
    )

    sample = projection.sample(
        n=min(6000, len(projection)),
        random_state=42
    )

    fig = px.scatter(
        sample,
        x="PC1",
        y="PC2",
        color="Digital profile",
        opacity=0.45,
        color_discrete_sequence=px.colors.qualitative.Pastel
    )

    coordinates = clustering["pca_coordinates"]

    fig.add_trace(go.Scatter(
        x=[coordinates["PC1"]],
        y=[coordinates["PC2"]],
        mode="markers+text",
        text=["YOU"],
        textposition="top center",
        marker=dict(
            size=18,
            color="#28243D",
            symbol="diamond",
            line=dict(width=2, color="white")
        ),
        name="Your profile"
    ))

    fig.update_layout(height=550)

    st.plotly_chart(fig, use_container_width=True)

    st.subheader(
        f"Your cluster: {clustering['cluster_name']}"
    )

    profile = pd.DataFrame(
        list(clustering["profile"].items()),
        columns=["Feature", "Cluster average"]
    )

    profile["Feature"] = profile["Feature"].apply(
        feature_label
    )

    st.dataframe(
        profile.round(2),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "K-Means groups similar records. "
        "Cluster membership is not a diagnosis "
        "or a validated personality type."
    )

    summary_path = REPORTS_DIR / "clustering_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        a, b, c = st.columns(3)
        a.metric("Selected K", summary["best_k"])
        b.metric("Test silhouette", f"{summary['test_silhouette']:.4f}")
        c.metric("PCA variance (2D)", f"{summary['pca_explained_variance']:.2%}")
        st.caption("Cluster names are descriptive, based on relative group means, not validated personality types.")

    c1, c2 = st.columns(2)

    with c1:

        path = REPORTS_DIR / "elbow_method.png"

        if path.exists():
            st.image(str(path))

    with c2:

        path = REPORTS_DIR / "silhouette_analysis.png"

        if path.exists():
            st.image(str(path))


# Optimization

with optimization:

    st.header("Genetic optimization")

    st.write(
        "Explore alternative behavioral profiles "
        "using an evolutionary optimization algorithm."
    )

    population_size = st.slider(
        "Population size",
        20, 100, 40, 20
    )

    generations = st.slider(
        "Number of generations",
        5, 60, 20, 5
    )

    if st.button(
        "Run genetic optimization",
        type="primary"
    ):

        with st.spinner("Evaluating alternative profiles..."):

            st.session_state.optimization = engine.optimize(
                user,
                population_size=population_size,
                generations=generations
            )

    if "optimization" in st.session_state:

        optimized = st.session_state.optimization

        before = optimized["before"]
        after = optimized["after"]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Initial fitness",
            f"{before['fitness']:.3f}"
        )

        c2.metric(
            "Optimized fitness",
            f"{after['fitness']:.3f}",
            delta=f"{after['fitness'] - before['fitness']:.3f}"
        )

        c3.metric(
            "Scenario risk index",
            f"{after['risk_score']:.1f}/100",
            delta=f"{after['risk_score'] - before['risk_score']:.1f}",
            delta_color="inverse"
        )

        st.subheader("Predicted productivity (normalized class expectation)")

        a, b = st.columns(2)
        a.metric("Before", f"{before['productivity_score']:.4f}")
        b.metric("After", f"{after['productivity_score']:.4f}")
        if abs(after["productivity_score"] - before["productivity_score"]) < 1e-8:
            st.info("The predicted productivity score did not change. Any fitness improvement comes from the other objective terms.")

        st.subheader("Suggested behavioral changes")

        changes = pd.DataFrame(optimized["changes"])

        changes["feature"] = changes["feature"].apply(
            feature_label
        )

        st.dataframe(
            changes,
            hide_index=True,
            use_container_width=True
        )

        st.subheader("Evolution history")

        history = pd.DataFrame(optimized["history"])

        history["best_so_far"] = history["maximum"].cummax()

        fig = px.line(
            history,
            x="generation",
            y=["best_so_far", "average"],
            color_discrete_sequence=[
                "#9275C1", "#80B5A2"
            ]
        )

        fig.update_layout(
            yaxis_title="Fitness",
            legend_title="Evolution statistics"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.download_button(
            "Download optimization results",
            data=changes.to_csv(index=False),
            file_name="focusdna_optimization.csv",
            mime="text/csv"
        )

    st.caption(
        "Experimental model-based scenarios only. "
        "Optimization does not demonstrate causal effects "
        "or guarantee improved real-world productivity."
    )


# Models

with models:

    st.header("Model performance")

    metrics = []

    for name in ["knn", "decision_tree", "dummy"]:

        row = {"Model": name}

        row.update({
            key: value
            for key, value in engine.metrics[name].items()
            if isinstance(value, (int, float))
        })

        metrics.append(row)

    metrics_df = pd.DataFrame(metrics)

    st.dataframe(
        metrics_df.round(4),
        hide_index=True,
        use_container_width=True
    )

    fig = px.bar(
        metrics_df,
        x="Model",
        y=[
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro"
        ],
        barmode="group"
    )

    fig.update_layout(
        yaxis_range=[0, 1],
        yaxis_title="Score"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Accuracy, precision, recall and F1 Macro are test-set metrics. "
        "Model selection uses training cross-validation F1 Macro."
    )

    st.subheader("Confusion matrices")

    c1, c2 = st.columns(2)

    with c1:

        path = REPORTS_DIR / "knn_confusion_matrix.png"

        if path.exists():
            st.image(str(path))

    with c2:

        path = REPORTS_DIR / "decision_tree_confusion_matrix.png"

        if path.exists():
            st.image(str(path))

    st.subheader("Decision Tree visualization")

    tree_path = REPORTS_DIR / "decision_tree.png"

    if tree_path.exists():
        st.image(str(tree_path))

    importance_path = REPORTS_DIR / "feature_importance.png"

    if importance_path.exists():
        st.image(str(importance_path))

    with st.expander("Model hyperparameters"):
        st.json({
            name: engine.metrics[name].get("best_params", {})
            for name in ["knn", "decision_tree"]
        })

    rules_path = REPORTS_DIR / "decision_tree_rules.txt"

    if rules_path.exists():

        with st.expander("Learned decision rules"):
            st.code(rules_path.read_text(encoding="utf-8"))


# Model diagnostics

with diagnostics:
    st.header("Model diagnostics & limitations")
    st.caption("Stored experimental results; no models are retrained in this view.")

    st.subheader("01 / Decision Tree ablation study")
    ablation_path = REPORTS_DIR / "tree_ablation.csv"
    if ablation_path.exists():
        ablation = pd.read_csv(ablation_path)
        selected = best_ablation_rows(ablation)
        fig = px.bar(
            selected, x="features", y=["cv_f1_macro", "test_f1_macro"],
            barmode="group", color_discrete_sequence=["#9275C1", "#80B5A2"],
            labels={"features": "Feature set", "value": "F1 Macro", "variable": "Evaluation"},
        )
        fig.update_layout(yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(selected[["features", "depth", "min_samples_leaf", "criterion", "cv_f1_macro", "test_f1_macro", "test_accuracy", "used_features"]].round(4), hide_index=True)
        st.caption("The configuration for each feature set is selected by training CV F1 Macro within the ablation grid. The dummy baseline uses the majority class. The ablation grid can differ from the main training grid.")
        with st.expander("All ablation experiments"):
            st.dataframe(ablation.round(4), hide_index=True)
    else:
        st.info("Run python -m src.classification.diagnostics to generate the ablation report.")

    tree = engine.decision_tree.named_steps["classifier"]
    importance = pd.DataFrame({
        "Feature": list(engine.decision_tree.feature_names_in_),
        "Importance": tree.feature_importances_,
    }).sort_values("Importance", ascending=True)
    st.subheader("Learned feature importance")
    fig = px.bar(importance, x="Importance", y="Feature", orientation="h", color_discrete_sequence=["#9275C1"])
    fig.update_layout(height=470, xaxis_range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)
    used = importance[importance["Importance"] > 0]
    st.write(f"Features used in splits: {len(used)} / {len(importance)}")
    if len(used) == 1:
        st.warning(f"The trained tree uses only {used.iloc[0]['Feature']}. Changing other features cannot change its prediction. This may indicate a proxy feature or limited predictive signal, but does not by itself prove target leakage.")

    st.subheader("02 / Clustering evaluation")
    summary_path = REPORTS_DIR / "clustering_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        comparison = pd.DataFrame({
            "Evaluation space": ["Original model / 13 features", "New model / 3 digital features", "New labels / original space"],
            "Silhouette": [summary["baseline_13_features_test_silhouette"], summary["test_silhouette"], summary["new_labels_in_original_space_silhouette"]],
        })
        fig = px.bar(comparison, x="Evaluation space", y="Silhouette", color_discrete_sequence=["#9275C1"])
        fig.update_layout(yaxis_range=[-1, 1])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(comparison.round(4), hide_index=True)
        st.caption("Scores in different feature spaces are not directly comparable as evidence of improvement of the full behavioral model. The new groups describe digital activity only; their separation remains limited.")
        st.write(f"Training / validation / test: {summary['training_samples']:,} / {summary['validation_samples']:,} / {summary['test_samples']:,}")
        st.write(f"Selected K: {summary['best_k']} (validation silhouette); two-component PCA variance: {summary['pca_explained_variance']:.2%}.")
        st.dataframe(pd.DataFrame(summary["metrics"]).round(4), hide_index=True)

    st.subheader("03 / Scientific limitations")
    st.markdown("""
- The dataset does not establish causal relationships between habits and productivity.
- Job satisfaction may act as a proxy for the target; its provenance must be verified before real-world use.
- Repeated experiments on the existing test split are exploratory; independent external validation is still required.
- Cluster labels describe relative group means, not personality or health categories.
- Expert rules and their weights are illustrative, not clinically validated.
- Genetic optimization improves the defined fitness function, not necessarily actual productivity.
    """)


# Footer

st.divider()

st.caption(
    "FocusDNA © 2026 | Hybrid Artificial Intelligence System | "
    "Academic project — Sztuczna Inteligencja"
)
