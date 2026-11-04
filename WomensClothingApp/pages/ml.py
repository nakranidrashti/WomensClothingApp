
import streamlit as st
import pandas as pd

from utils.data_loader import load_data


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("Machine Learning")
st.caption(
    "Explore the machine learning workflow, model development, "
    "feature engineering, and prediction methodology."
)

st.divider()


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

try:
    df = load_data()

except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# --------------------------------------------------
# PROJECT OVERVIEW
# --------------------------------------------------

st.subheader("Modeling Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Dataset Records", f"{len(df):,}")
col2.metric("Available Features", f"{len(df.columns):,}")

target_available = "recommend_flag" in df.columns

col3.metric(
    "Target Variable",
    "Available" if target_available else "Unavailable"
)


st.divider()


# --------------------------------------------------
# PREDICTION OBJECTIVE
# --------------------------------------------------

st.subheader("Prediction Objective")

st.markdown(
    """
    The machine learning component focuses on analyzing customer
    review information and identifying patterns associated with
    product recommendation behavior.

    **Target variable:** `recommend_flag`

    This is a binary classification problem when the target is
    encoded as two classes (0 and 1).
    """
)

if target_available:

    target_distribution = (
        df["recommend_flag"]
        .value_counts(dropna=False)
        .sort_index()
        .reset_index()
    )

    target_distribution.columns = [
        "Target Class",
        "Record Count"
    ]

    st.markdown("**Target Class Distribution**")

    st.dataframe(
        target_distribution,
        use_container_width=True,
        hide_index=True
    )


st.divider()


# --------------------------------------------------
# MODEL DEVELOPMENT WORKFLOW
# --------------------------------------------------

st.subheader("Machine Learning Workflow")

workflow = [
    (
        "01 — Data Preparation",
        "Prepare the dataset, inspect missing values, "
        "remove duplicates, and prepare relevant features."
    ),
    (
        "02 — Feature Engineering",
        "Transform numerical, categorical, and text features "
        "into a format suitable for machine learning."
    ),
    (
        "03 — Train-Test Split",
        "Separate the data into training and testing sets "
        "for model development and evaluation."
    ),
    (
        "04 — Model Training",
        "Train classification models using the prepared "
        "training data."
    ),
    (
        "05 — Hyperparameter Tuning",
        "Search for suitable model parameters using "
        "cross-validation and optimization techniques."
    ),
    (
        "06 — Model Evaluation",
        "Compare models using accuracy, F1-score, ROC-AUC, "
        "and other relevant evaluation metrics."
    )
]

for title, description in workflow:

    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.write(description)


st.divider()


# --------------------------------------------------
# MODEL TYPES
# --------------------------------------------------

st.subheader("Models Used in the Project")

models = pd.DataFrame({
    "Model": [
        "XGBoost Classifier",
        "Gradient Boosting Classifier",
        "Bayesian Optimized XGBoost"
    ],
    "Model Type": [
        "Ensemble Learning",
        "Ensemble Learning",
        "Hyperparameter-Optimized Ensemble"
    ],
    "Objective": [
        "Learn complex patterns through gradient boosting.",
        "Combine sequential weak learners to improve predictions.",
        "Optimize XGBoost hyperparameters using Bayesian optimization."
    ]
})

st.dataframe(
    models,
    use_container_width=True,
    hide_index=True
)


st.divider()


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

st.subheader("Feature Engineering")

st.markdown(
    """
    The project uses multiple feature engineering approaches:

    - **Numerical features:** customer and review-related numerical information.
    - **Text features:** review text transformed into numerical representations.
    - **Categorical features:** encoded categorical information.
    - **Feature selection:** Recursive Feature Elimination (RFE).
    - **Permutation importance:** assess the contribution of features.
    - **Dimensionality reduction:** Truncated Singular Value Decomposition (Truncated SVD).
    """
)


st.divider()


# --------------------------------------------------
# CROSS-VALIDATION
# --------------------------------------------------

st.subheader("Model Validation Strategy")

st.markdown(
    """
    Cross-validation helps assess model performance across
    different training and validation splits.

    **Techniques used in the project:**

    - Stratified K-Fold Cross-Validation
    - Leave-One-Out Cross-Validation (LOOCV) on a small sample
    - Comparison of performance stability across folds
    """
)


st.divider()


# --------------------------------------------------
# NOTE
# --------------------------------------------------

st.info(
    "Detailed model scores, comparisons, and evaluation "
    "visualizations are presented on the Model Evaluation page."
)


st.caption(
    "Clothing Intelligence | Machine Learning"
)
