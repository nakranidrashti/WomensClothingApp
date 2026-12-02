
import streamlit as st
import pandas as pd
import plotly.express as px


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("Model Evaluation")
st.caption(
    "Compare classification performance and evaluate "
    "the effectiveness of different machine learning models."
)

st.divider()


# --------------------------------------------------
# VERIFIED MODEL RESULTS
# --------------------------------------------------

# Results from the completed Women's Clothing ML assignment.

model_results = pd.DataFrame({
    "Model": [
        "Baseline XGBoost",
        "Gradient Boosting",
        "Bayesian Optimized XGBoost"
    ],
    "Accuracy": [
        0.9442,
        0.9417,
        0.9444
    ],
    "F1 Score": [
        0.9658,
        0.9643,
        0.9661
    ],
    "ROC-AUC": [
        0.9795,
        0.9792,
        0.9806
    ]
})


# --------------------------------------------------
# BEST MODEL
# --------------------------------------------------

best_model = model_results.loc[
    model_results["ROC-AUC"].idxmax()
]

st.subheader("Best Performing Model")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Best Model",
    best_model["Model"]
)

col2.metric(
    "Accuracy",
    f"{best_model['Accuracy'] * 100:.2f}%"
)

col3.metric(
    "ROC-AUC",
    f"{best_model['ROC-AUC']:.4f}"
)


st.divider()


# --------------------------------------------------
# MODEL PERFORMANCE TABLE
# --------------------------------------------------

st.subheader("Model Performance Comparison")

display_results = model_results.copy()

for metric in ["Accuracy", "F1 Score", "ROC-AUC"]:
    display_results[metric] = (
        display_results[metric] * 100
    ).round(2)

st.dataframe(
    display_results,
    use_container_width=True,
    hide_index=True
)


st.divider()


# --------------------------------------------------
# METRIC COMPARISON
# --------------------------------------------------

st.subheader("Performance Metrics Comparison")

selected_metric = st.selectbox(
    "Select Evaluation Metric",
    options=[
        "Accuracy",
        "F1 Score",
        "ROC-AUC"
    ]
)

fig_metric = px.bar(
    model_results,
    x="Model",
    y=selected_metric,
    color="Model",
    text=selected_metric,
    color_discrete_sequence=px.colors.sequential.Purples,
    template="plotly_white"
)

fig_metric.update_layout(
    yaxis_title=selected_metric,
    xaxis_title="Model",
    yaxis=dict(
        tickformat=".0%",
        range=[0, 1]
    ),
    showlegend=False
)

fig_metric.update_traces(
    texttemplate="%{y:.2%}",
    textposition="outside"
)

st.plotly_chart(
    fig_metric,
    use_container_width=True
)


st.divider()


# --------------------------------------------------
# OVERALL MODEL COMPARISON
# --------------------------------------------------

st.subheader("Overall Performance Comparison")

comparison_data = model_results.melt(
    id_vars="Model",
    value_vars=[
        "Accuracy",
        "F1 Score",
        "ROC-AUC"
    ],
    var_name="Metric",
    value_name="Score"
)

fig_comparison = px.bar(
    comparison_data,
    x="Model",
    y="Score",
    color="Metric",
    barmode="group",
    color_discrete_sequence=[
        "#635BDB",
        "#928CE8",
        "#C5C1F5"
    ],
    template="plotly_white",
    text="Score"
)

fig_comparison.update_layout(
    yaxis_title="Performance Score",
    xaxis_title="Model",
    yaxis=dict(
        tickformat=".0%",
        range=[0, 1]
    )
)

fig_comparison.update_traces(
    texttemplate="%{y:.2%}",
    textposition="outside"
)

st.plotly_chart(
    fig_comparison,
    use_container_width=True
)


st.divider()


# --------------------------------------------------
# FEATURE SELECTION COMPARISON
# --------------------------------------------------

st.subheader("Feature Selection and Dimensionality Reduction")

feature_results = pd.DataFrame({
    "Technique": [
        "Recursive Feature Elimination (RFE)",
        "Permutation Importance",
        "Truncated SVD"
    ],
    "Features / Components": [
        100,
        148,
        100
    ],
    "Accuracy": [
        0.9442,
        0.9412,
        0.9397
    ],
    "F1 Score": [
        0.9659,
        0.9641,
        0.9633
    ],
    "ROC-AUC": [
        0.9804,
        0.9789,
        0.9775
    ]
})

st.dataframe(
    feature_results,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "The feature-selection results are reported separately "
    "from the main model comparison because they represent "
    "different feature-processing experiments."
)


st.divider()


# --------------------------------------------------
# CROSS-VALIDATION RESULT
# --------------------------------------------------

st.subheader("Cross-Validation Experiment")

col1, col2 = st.columns(2)

col1.metric(
    "LOOCV Sample Size",
    "100"
)

col2.metric(
    "LOOCV Accuracy",
    "88.00%"
)

st.info(
    "LOOCV was performed on a 100-row sample as a small-sample "
    "validation experiment. Its accuracy should not be directly "
    "compared with the main test-set scores because the evaluation "
    "settings and sample sizes differ."
)


st.divider()


# --------------------------------------------------
# MODEL INTERPRETATION
# --------------------------------------------------

st.subheader("Evaluation Insights")

st.markdown(
    f"""
    - **Bayesian Optimized XGBoost** achieved the highest ROC-AUC
      ({best_model["ROC-AUC"]:.4f}) among the three compared models.
    - It also achieved the highest recorded accuracy and F1-score
      in this comparison.
    - All three models produced strong evaluation scores.
    - Feature-selection experiments showed that RFE retained
      competitive performance with 100 selected features.
    """
)

st.warning(
    "These metrics describe the recorded evaluation experiments. "
    "High scores alone do not establish that a model will generalize "
    "equally well to new customer reviews."
)


st.caption(
    "Clothing Intelligence | Model Evaluation"
)
