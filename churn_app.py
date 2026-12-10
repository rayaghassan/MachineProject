"""Telecom customer churn decision support using the frozen project model."""

import pickle
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_curve

from churn_prediction import predict_customer, validate_model_artifact
from split_dataset import FEATURES, NUMERIC, PROJECT_DIR, TARGET
from compare_models import load_saved_partitions

MODEL_PATH = PROJECT_DIR / "churn_random_forest.joblib"
RESULTS = PROJECT_DIR / "results"
OOF_METRICS = {
    "oof_precision": "Precision",
    "oof_recall": "Recall",
    "oof_f1": "F1-score",
    "oof_roc_auc": "ROC-AUC",
}
HOLDOUT_METRICS = {
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
}
METRIC_ORDER = ["Precision", "Recall", "F1-score", "ROC-AUC"]
METRIC_COLORS = ["#008c8c", "#183650", "#4f8d96", "#83bdb8"]
MODEL_NAMES = {
    "Dummy (most frequent)": "Majority baseline",
}
MODEL_COLORS = ["#506977", "#008c8c", "#376984", "#6c9e9a", "#183650", "#8baeb0"]
FIELDS = [
    ("Call  Failure", "Failed calls", "Number of failed calls recorded through month 9."),
    ("Seconds of Use", "Total call time (seconds)", "Total voice call duration through month 9."),
    ("Frequency of use", "Total calls", "Number of calls through month 9."),
    ("Frequency of SMS", "Text messages sent", "Number of text messages through month 9."),
    ("Distinct Called Numbers", "Distinct calling activity", "Count recorded in the Distinct Called Numbers field."),
    ("Subscription  Length", "Subscription length (months)", "Tenure measured at the month-9 scoring date."),
    ("Charge  Amount", "Charge band", "Recorded charge band. Code 10 occurs in the data, but its meaning is undocumented."),
]
CATEGORIES = [
    ("Complains", "Complaint recorded", [0, 1], {0: "No", 1: "Yes"}, "Whether a complaint was recorded by month 9."),
    ("Age Group", "Age group", [1, 2, 3, 4, 5], None, "Recorded age group, from 1 (younger) to 5 (older)."),
    ("Tariff Plan", "Tariff plan", [1, 2], {1: "Pay as you go", 2: "Contractual"}, "Plan recorded at the scoring date."),
]
DEMO_A = [2, 400, 30, 15, 8, 12, 5, 0, 3, 1]
DEMO_B = [0, 318, 5, 7, 4, 39, 0, 0, 2, 1]


def metric_chart_data(frame, category_column, metric_columns):
    data = frame[[category_column, *metric_columns]].copy()
    data[category_column] = data[category_column].replace(MODEL_NAMES)
    data = data.rename(columns={
        category_column: "Group",
        **{column: OOF_METRICS.get(column, HOLDOUT_METRICS.get(column, column))
           for column in metric_columns},
    })
    return data.melt(id_vars="Group", var_name="Metric", value_name="Score")


def grouped_metric_chart(data, group_title):
    group_order = data["Group"].drop_duplicates().tolist()
    return (
        alt.Chart(data)
        .mark_bar(size=11)
        .encode(
            x=alt.X(
                "Score:Q",
                title="Score",
                scale=alt.Scale(domain=[0, 1], nice=False),
                axis=alt.Axis(format=".0%", values=[0, 0.2, 0.4, 0.6, 0.8, 1]),
            ),
            y=alt.Y(
                "Group:N",
                title=group_title,
                sort=group_order,
                axis=alt.Axis(labelLimit=260),
            ),
            yOffset=alt.YOffset("Metric:N", sort=METRIC_ORDER),
            color=alt.Color(
                "Metric:N",
                sort=METRIC_ORDER,
                scale=alt.Scale(domain=METRIC_ORDER, range=METRIC_COLORS),
                legend=alt.Legend(title="Metric", orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Group:N", title=group_title),
                alt.Tooltip("Metric:N", title="Metric"),
                alt.Tooltip("Score:Q", title="Score", format=".3f"),
            ],
        )
        .properties(height=max(240, 54 * len(group_order)))
        .configure_view(stroke=None)
    )


def pooled_roc_data(predictions, comparison):
    auc_by_model = comparison.set_index("model")["oof_roc_auc"]
    curves = []
    for model in comparison["model"]:
        subset = predictions.loc[predictions["model"] == model]
        false_positive_rate, true_positive_rate, _ = roc_curve(
            subset["actual"], subset["score"],
        )
        auc = float(auc_by_model.loc[model])
        display_name = MODEL_NAMES.get(model, model)
        series = display_name
        curves.extend({
            "Series": series,
            "False positive rate": float(fpr),
            "True positive rate": float(tpr),
            "AUC": auc,
        } for fpr, tpr in zip(false_positive_rate, true_positive_rate, strict=True))
    return pd.DataFrame(curves)


def holdout_confusion_data(holdout):
    clean = holdout.loc[holdout["scenario"] == "Clean holdout"].iloc[0]
    return pd.DataFrame([
        {"Actual": "Stayed (0)", "Predicted": "Stayed (0)", "Count": int(clean["tn"])},
        {"Actual": "Stayed (0)", "Predicted": "Churned (1)", "Count": int(clean["fp"])},
        {"Actual": "Churned (1)", "Predicted": "Stayed (0)", "Count": int(clean["fn"])},
        {"Actual": "Churned (1)", "Predicted": "Churned (1)", "Count": int(clean["tp"])},
    ])


def feature_histogram_data(training):
    labels = {name: label for name, label, _ in FIELDS}
    histograms = []
    for feature in NUMERIC:
        values = training[feature].dropna().to_numpy()
        if not len(values):
            raise ValueError(f"No training values are available for {feature}.")
        counts, edges = np.histogram(values, bins=25)
        histograms.extend({
            "Feature": labels[feature],
            "Start": float(start),
            "End": float(end),
            "Records": int(count),
        } for start, end, count in zip(edges[:-1], edges[1:], counts, strict=True))
    return pd.DataFrame(histograms)


def set_profile(values):
    for (name, *_), value in zip(FIELDS + CATEGORIES, values):
        st.session_state[name] = value
    st.session_state.pop("result", None)


def render_customer_form():
    with st.form("customer", border=True):
        activity, account = st.columns(2)
        for index, (name, label, help_text) in enumerate(FIELDS):
            with activity if index < 5 else account:
                if index == 0:
                    st.subheader("Usage")
                if index == 5:
                    st.subheader("Account")
                options = {"min_value": 0, "step": 1, "value": None, "key": name, "help": help_text}
                if name == "Charge  Amount":
                    options["max_value"] = 10
                st.number_input(label, **options)
        with account:
            for name, label, choices, labels, help_text in CATEGORIES:
                st.selectbox(label, choices, index=None, key=name,
                             format_func=labels.get if labels else str, help=help_text)
        submitted = st.form_submit_button("Analyze Customer", type="primary")
    customer = {name: st.session_state.get(name) for name in FEATURES}
    return submitted, customer


def prediction_tab(artifact):
    st.subheader("Customer Prediction")
    st.write("Enter information available at the end of month 9 to assess outreach priority.")
    a, b, reset = st.columns(3)
    a.button("Load flagged example", on_click=set_profile, args=(DEMO_A,), width="stretch")
    b.button("Load no-flag example", on_click=set_profile, args=(DEMO_B,), width="stretch")
    reset.button("Reset", on_click=set_profile, args=([None] * 10,), width="stretch")
    submitted, customer = render_customer_form()

    if submitted:
        st.session_state.pop("result", None)
        if any(value is None for value in customer.values()):
            st.warning("Fill in all ten inputs. Enter 0 where the recorded count is zero.")
        else:
            try:
                st.session_state["result"] = predict_customer(artifact, customer)
            except (AttributeError, IndexError, TypeError, ValueError) as error:
                st.error(f"Could not score this input with the saved model: {error}")

    if "result" in st.session_state:
        score, outreach = st.session_state["result"]
        threshold = artifact["threshold"]
        with st.container(border=True, key="prediction_result"):
            st.subheader("Analysis result")
            decision, score_column, threshold_column = st.columns([1.4, 1, 1])
            if outreach:
                decision_text = "Review this customer for a retention conversation and investigate their service needs."
                decision.warning("Flag for outreach")
            else:
                decision_text = "Continue routine customer support and monitor changes in usage or service needs."
                decision.success("No outreach flag")
            decision.write(decision_text)
            score_column.metric("Model score (uncalibrated)", f"{score:.3f}")
            threshold_column.metric("Outreach threshold", f"{threshold:.2f}")

            track = pd.DataFrame({"measure": ["Score"], "start": [0.0], "end": [1.0]})
            score_bar = pd.DataFrame({"measure": ["Score"], "start": [0.0], "end": [score]})
            threshold_marker = pd.DataFrame({"threshold": [threshold]})
            x_axis = alt.X(
                "start:Q",
                scale=alt.Scale(domain=[0, 1], nice=False),
                axis=alt.Axis(title=None, format=".0%", values=[0, 0.2, 0.4, 0.6, 0.8, 1]),
            )
            y_axis = alt.Y("measure:N", title=None, axis=None)
            chart = (
                alt.Chart(track)
                .mark_bar(size=20, color="#e4edf0")
                .encode(x=x_axis, x2="end:Q", y=y_axis)
                + alt.Chart(score_bar)
                .mark_bar(size=20, color="#008c8c")
                .encode(x=x_axis, x2="end:Q", y=y_axis)
                + alt.Chart(threshold_marker)
                .mark_rule(color="#183650", strokeDash=[5, 4], strokeWidth=2)
                .encode(x=alt.X("threshold:Q", scale=alt.Scale(domain=[0, 1], nice=False)))
            ).properties(height=70)
            st.altair_chart(chart, width="stretch", theme="streamlit", key="score_visualization")
            st.caption(
                f"Teal bar: model score {score:.3f} · Dashed navy marker: threshold {threshold:.2f}. "
                "Scores at or above the threshold are flagged."
            )
            st.caption("The score is uncalibrated and is not a guaranteed probability of churn. A retention analyst makes the final decision.")


def performance_tab(threshold):
    st.subheader("Model Performance")
    comparison = pd.read_csv(RESULTS / "model_comparison.csv").set_index("model")
    predictions = pd.read_csv(RESULTS / "oof_predictions.csv")
    holdout = pd.read_csv(RESULTS / "holdout_robustness_metrics.csv")
    costs = pd.read_csv(RESULTS / "threshold_cost.csv")

    st.markdown("#### Training validation · pooled out-of-fold")
    st.write("Each training row is scored once by the fold that excluded it. The grouped bars show independent pooled OOF metrics; they are not additive.")
    oof_columns = list(OOF_METRICS)
    oof_chart_data = metric_chart_data(
        comparison.reset_index(), "model", oof_columns,
    )
    st.altair_chart(
        grouped_metric_chart(oof_chart_data, "Classifier"),
        width="stretch",
        theme="streamlit",
        key="pooled_oof_comparison",
    )
    oof_table = comparison[oof_columns].reset_index().rename(columns={
        "model": "Model",
        **OOF_METRICS,
    })
    oof_table["Model"] = oof_table["Model"].replace(MODEL_NAMES)
    metric_columns = list(OOF_METRICS.values())
    metric_config = {
        column: st.column_config.NumberColumn(format="%.3f")
        for column in metric_columns
    }
    st.dataframe(oof_table, column_config=metric_config, width="stretch", hide_index=True)

    st.markdown("#### Pooled out-of-fold ROC curves")
    st.write("Curves use the saved training-fold predictions; the diagonal is the no-discrimination baseline.")
    roc_data = pooled_roc_data(predictions, comparison.reset_index())
    series_order = roc_data["Series"].drop_duplicates().tolist()
    roc_chart = alt.Chart(roc_data).mark_line().encode(
        x=alt.X(
            "False positive rate:Q",
            scale=alt.Scale(domain=[0, 1], nice=False),
            axis=alt.Axis(format=".0%", title="False positive rate"),
        ),
        y=alt.Y(
            "True positive rate:Q",
            scale=alt.Scale(domain=[0, 1], nice=False),
            axis=alt.Axis(format=".0%", title="True positive rate"),
        ),
        color=alt.Color(
            "Series:N",
            sort=series_order,
            scale=alt.Scale(domain=series_order, range=MODEL_COLORS),
            legend=alt.Legend(title="Classifier", orient="bottom", columns=1, labelLimit=220),
        ),
        tooltip=[
            alt.Tooltip("Series:N", title="Classifier"),
            alt.Tooltip("False positive rate:Q", format=".3f"),
            alt.Tooltip("True positive rate:Q", format=".3f"),
            alt.Tooltip("AUC:Q", title="Pooled OOF ROC-AUC", format=".3f"),
        ],
    )
    diagonal = alt.Chart(pd.DataFrame({
        "False positive rate": [0.0, 1.0],
        "True positive rate": [0.0, 1.0],
    })).mark_line(color="#506977", strokeDash=[5, 4], strokeWidth=1.5).encode(
        x="False positive rate:Q",
        y="True positive rate:Q",
    )
    st.altair_chart(
        (diagonal + roc_chart).properties(height=340).configure_view(stroke=None),
        width="stretch",
        theme="streamlit",
        key="pooled_oof_roc",
    )

    st.markdown("#### Threshold optimization · training validation")
    finite_costs = costs.loc[np.isfinite(costs["threshold"])].copy()
    selected = costs.loc[(costs["threshold"] - threshold).abs().idxmin()]
    st.write(
        f"At the frozen threshold **{threshold:.2f}**, pooled OOF validation recorded "
        f"{int(selected['fp'])} false positives and {int(selected['fn'])} false negatives "
        f"(cost {int(selected['cost'])}, using FP + 5 × FN)."
    )
    cost_axis_max = int(np.ceil(finite_costs["cost"].max() / 500) * 500)
    cost_line = alt.Chart(finite_costs).mark_line(color="#008c8c", strokeWidth=2).encode(
        x=alt.X(
            "threshold:Q",
            scale=alt.Scale(domain=[0, 1], nice=False),
            axis=alt.Axis(format=".2f", title="Class-1 score threshold"),
        ),
        y=alt.Y(
            "cost:Q",
            title="Error cost",
            scale=alt.Scale(domain=[0, cost_axis_max], nice=False),
        ),
        tooltip=[
            alt.Tooltip("threshold:Q", title="Threshold", format=".3f"),
            alt.Tooltip("fp:Q", title="False positives", format=".0f"),
            alt.Tooltip("fn:Q", title="False negatives", format=".0f"),
            alt.Tooltip("cost:Q", title="Error cost", format=".0f"),
        ],
    )
    selected_data = pd.DataFrame([selected])
    selected_rule = alt.Chart(selected_data).mark_rule(
        color="#183650", strokeDash=[5, 4], strokeWidth=2,
    ).encode(x="threshold:Q")
    selected_point = alt.Chart(selected_data).mark_point(
        filled=True, color="#008c8c", size=100, stroke="#ffffff", strokeWidth=1,
    ).encode(
        x="threshold:Q",
        y="cost:Q",
        tooltip=[
            alt.Tooltip("threshold:Q", title="Selected threshold", format=".2f"),
            alt.Tooltip("fp:Q", title="False positives", format=".0f"),
            alt.Tooltip("fn:Q", title="False negatives", format=".0f"),
            alt.Tooltip("cost:Q", title="Error cost", format=".0f"),
        ],
    )
    st.altair_chart(
        (cost_line + selected_rule + selected_point).properties(height=260).configure_view(stroke=None),
        width="stretch",
        theme="streamlit",
        key="threshold_error_cost",
    )

    st.markdown("#### Final holdout · reporting only")
    st.write("The frozen model and 0.23 threshold are reported on the untouched holdout. These results were not used for model selection.")
    holdout_table = holdout.rename(columns={
        "scenario": "Scenario",
        **HOLDOUT_METRICS,
        "tn": "TN",
        "fp": "FP",
        "fn": "FN",
        "tp": "TP",
    }).copy()
    count_columns = ["TN", "FP", "FN", "TP"]
    for column in count_columns:
        holdout_table[column] = holdout_table[column].astype("int64")
    holdout_config = {
        **{
            column: st.column_config.NumberColumn(format="%.3f")
            for column in HOLDOUT_METRICS.values()
        },
        **{
            column: st.column_config.NumberColumn(format="%d")
            for column in count_columns
        },
    }
    st.dataframe(holdout_table, column_config=holdout_config, width="stretch", hide_index=True)

    clean = holdout.loc[holdout["scenario"] == "Clean holdout"].iloc[0]
    confusion = holdout_confusion_data(holdout)
    confusion_bars = alt.Chart(confusion).mark_rect(
        stroke="white", strokeWidth=2,
    ).encode(
        x=alt.X(
            "Predicted:N",
            sort=["Stayed (0)", "Churned (1)"],
            axis=alt.Axis(orient="top", title="Predicted"),
        ),
        y=alt.Y(
            "Actual:N",
            sort=["Stayed (0)", "Churned (1)"],
            axis=alt.Axis(title="Actual"),
        ),
        color=alt.Color(
            "Count:Q",
            scale=alt.Scale(domain=[0, int(confusion["Count"].max())], range=["#e4edf0", "#008c8c"]),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("Actual:N"),
            alt.Tooltip("Predicted:N"),
            alt.Tooltip("Count:Q", format=",d"),
        ],
    )
    confusion_labels = alt.Chart(confusion).mark_text(fontSize=18, fontWeight="bold").encode(
        x=alt.X("Predicted:N", sort=["Stayed (0)", "Churned (1)"]),
        y=alt.Y("Actual:N", sort=["Stayed (0)", "Churned (1)"]),
        text=alt.Text("Count:Q", format=",d"),
        color=alt.condition(
            alt.datum.Count > int(confusion["Count"].max()) / 2,
            alt.value("white"),
            alt.value("#183650"),
        ),
    )
    st.altair_chart(
        (confusion_bars + confusion_labels).properties(width=380, height=260).configure_view(stroke=None),
        width="stretch",
        theme="streamlit",
        key="final_holdout_confusion",
    )
    st.caption(
        f"Clean holdout confusion counts: TN {int(clean['tn'])} · FP {int(clean['fp'])} · "
        f"FN {int(clean['fn'])} · TP {int(clean['tp'])}."
    )

    st.markdown("#### Robustness scenarios · final holdout simulations")
    st.write("Each scenario reuses the same holdout customers with the documented perturbation; the four metrics remain independent.")
    robustness_data = metric_chart_data(
        holdout, "scenario", list(HOLDOUT_METRICS),
    )
    st.altair_chart(
        grouped_metric_chart(robustness_data, "Holdout scenario"),
        width="stretch",
        theme="streamlit",
        key="holdout_robustness",
    )


def dataset_tab():
    st.subheader("Dataset Overview")
    train, holdout = load_saved_partitions("train_indices", "test_indices")
    total = len(train) + len(holdout)
    st.write(f"**{total:,} records** · **{len(FEATURES)} retained input features** · **{len(train):,} training** · **{len(holdout):,} holdout**")
    counts = pd.concat([train[TARGET], holdout[TARGET]]).value_counts().reindex([0, 1], fill_value=0)
    class_distribution = pd.DataFrame({
        "Class": ["Stayed (0)", "Churned (1)"],
        "Customers": [int(counts.loc[0]), int(counts.loc[1])],
    })
    st.markdown("#### Class distribution · complete dataset")
    customer_axis_max = int(np.ceil(class_distribution["Customers"].max() / 500) * 500)
    class_bars = alt.Chart(class_distribution).mark_bar().encode(
        x=alt.X(
            "Customers:Q",
            title="Customers",
            scale=alt.Scale(domain=[0, customer_axis_max], nice=False),
            axis=alt.Axis(format=",d"),
        ),
        y=alt.Y("Class:N", sort=["Stayed (0)", "Churned (1)"], title=None),
        color=alt.Color(
            "Class:N",
            scale=alt.Scale(domain=["Stayed (0)", "Churned (1)"], range=["#183650", "#008c8c"]),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("Class:N"),
            alt.Tooltip("Customers:Q", format=",d"),
        ],
    )
    st.altair_chart(
        class_bars.properties(height=150).configure_view(stroke=None),
        width="stretch",
        theme="streamlit",
        key="dataset_class_distribution",
    )
    st.dataframe(
        class_distribution,
        column_config={"Customers": st.column_config.NumberColumn(format="%d")},
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Numeric feature distributions · training partition")
    st.write("Histograms use training-partition values only. Each feature has an independent horizontal scale.")
    histograms = feature_histogram_data(train)
    feature_histograms = alt.Chart(histograms).mark_bar(
        color="#008c8c", stroke="white", strokeWidth=0.5,
    ).encode(
        x=alt.X("Start:Q", title=None),
        x2="End:Q",
        y=alt.Y("Records:Q", title="Training records"),
        tooltip=[
            alt.Tooltip("Feature:N"),
            alt.Tooltip("Start:Q", format=".1f"),
            alt.Tooltip("End:Q", format=".1f"),
            alt.Tooltip("Records:Q", format=",d"),
        ],
    ).properties(height=105)
    feature_order = [next(label for name, label, _ in FIELDS if name == feature) for feature in NUMERIC]
    st.altair_chart(
        feature_histograms.facet(
            facet=alt.Facet(
                "Feature:N",
                sort=feature_order,
                title=None,
                header=alt.Header(labelFontWeight="bold", labelColor="#183650"),
            ),
            columns=1,
        ).resolve_scale(x="independent", y="independent"),
        width="stretch",
        theme="streamlit",
        key="training_feature_distributions",
    )
    st.markdown("#### Preprocessing and feature selection")
    st.write("Numeric values use median imputation and scaling. Categorical values use mode imputation and one-hot encoding. Each transformation is fitted within the training fold. Identical input profiles stay together in grouped validation.")
    st.write("Status, Age and Customer Value were excluded because of timing uncertainty, redundancy or an undocumented derivation. A six-input selection experiment was also compared with all ten inputs. The selected forest uses all ten.")


def main():
    st.set_page_config(page_title="Telecom Churn Decision Support", page_icon="📞", layout="wide")
    st.markdown("""
        <style>
        .block-container { max-width: 1280px; padding-top: 3.5rem; padding-bottom: 1.5rem; }
        h1, h2, h3 { color: #183650; }
        .churn-header { background: #183650; color: white; border-left: 5px solid #19b1a8;
                        border-radius: 10px; padding: 1.5rem 1.75rem; }
        .churn-header h1 { color: white; font-size: clamp(1.7rem, 4vw, 2.4rem);
                           display: block; line-height: 1.25; margin: 0 0 .4rem; padding: 0; }
        .churn-header p { color: #e4f2f3; margin: 0; }
        .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
                gap: .75rem; margin: 1rem 0 .5rem; }
        .kpi { border: 1px solid #d7e4e7; border-radius: 9px; padding: .8rem 1rem;
               background: #fff; }
        .kpi-label { color: #506977; font-size: .85rem; }
        .kpi-value { color: #183650; font-size: 1.4rem; font-weight: 700; }
        .stTabs [data-baseweb="tab-list"] { gap: .5rem; border-bottom: 1px solid #d7e4e7; }
        .stTabs [data-baseweb="tab"] { padding: .75rem 1rem; font-weight: 600; }
        .stTabs [aria-selected="true"] { color: #006d70; }
        .stTabs [data-testid="stVerticalBlock"] { gap: .65rem; }
        .stTabs h3, .stTabs h4 { margin-top: .2rem; margin-bottom: .2rem; }
        .stTabs [data-testid="stMarkdownContainer"] p { color: #344f60; }
        [data-baseweb="input"], [data-baseweb="select"] > div {
            border: 1px solid #9bb1ba; border-radius: 7px; background: #fff;
        }
        .st-key-prediction_result { border-left: 4px solid #008c8c; border-radius: 9px; }
        [data-testid="stCaptionContainer"] p { color: #506977 !important; opacity: 1; }
        @media (max-width: 600px) {
            .block-container { padding-top: 3rem; }
            .churn-header { padding: 1.2rem; }
            .stTabs [data-baseweb="tab"] { padding: .65rem .5rem; font-size: .85rem; }
        }
        </style>
        <div class="churn-header">
            <h1>Telecom Customer Churn</h1>
            <p>Decision support for customer retention</p>
        </div>
    """, unsafe_allow_html=True)
    try:
        artifact = joblib.load(MODEL_PATH)
        validate_model_artifact(artifact)
    except FileNotFoundError:
        st.error("The saved churn model is missing. Restore churn_random_forest.joblib from the project repository.")
        return
    except (AttributeError, EOFError, ImportError, KeyError, OSError, pickle.UnpicklingError, TypeError, ValueError) as error:
        st.error("The saved model could not be loaded or is incompatible. Use the Python and package versions listed in the README and the original project artifact.")
        st.caption(f"Load error: {error}")
        return
    train, holdout = load_saved_partitions("train_indices", "test_indices")
    holdout_results = pd.read_csv(RESULTS / "holdout_robustness_metrics.csv")
    clean_f1 = holdout_results.loc[holdout_results["scenario"] == "Clean holdout", "f1"].iloc[0]
    st.markdown(f"""
        <div class="kpis">
            <div class="kpi"><div class="kpi-label">Dataset size</div>
                <div class="kpi-value">{len(train) + len(holdout):,} customers</div></div>
            <div class="kpi"><div class="kpi-label">Clean holdout F1</div>
                <div class="kpi-value">{clean_f1:.3f}</div></div>
            <div class="kpi"><div class="kpi-label">Decision threshold</div>
                <div class="kpi-value">{artifact["threshold"]:.2f}</div></div>
        </div>
    """, unsafe_allow_html=True)
    prediction, performance, dataset = st.tabs(["Customer Prediction", "Model Performance", "Dataset Overview"])
    with prediction:
        prediction_tab(artifact)
    with performance:
        performance_tab(artifact["threshold"])
    with dataset:
        dataset_tab()
    st.divider()
    st.caption("An-Najah National University · Data Mining and Machine Learning semester project")


if __name__ == "__main__":
    main()
