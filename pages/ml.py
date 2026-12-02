import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.sparse import issparse
from nltk.sentiment import SentimentIntensityAnalyzer
from utils.data_loader import load_data

# --------------------------------------------------
# LOAD TRAINED MODEL AND PREPROCESSOR
# --------------------------------------------------

@st.cache_resource
def load_prediction_assets():

    app_folder = Path(__file__).resolve().parents[1]
    model_folder = app_folder / "saved_models"

    model_files = {
        "Baseline XGBoost": "baseline_xgb_model.pkl",
        "Tuned XGBoost": "tuned_xgb_model.pkl",
        "Bayesian XGBoost": "bayesian_xgb_model.pkl",
        "Logistic Regression L1": "logistic_regression_l1.pkl",
        "Logistic Regression L2": "logistic_regression_l2.pkl",
        "Random Forest": "random_forest_best.pkl"
    }

    models = {}

    for name, filename in model_files.items():
        models[name] = joblib.load(model_folder / filename)

    preprocessor = joblib.load(
        model_folder / "preprocessor.pkl"
    )

    feature_config = joblib.load(
        model_folder / "feature_config.pkl"
    )

    analyzer = SentimentIntensityAnalyzer()

    return models, preprocessor, feature_config, analyzer


def display_shap_explanation(
    model,
    model_name,
    processed_input,
    preprocessor,
    df
):

    st.markdown("### SHAP Feature Explanation")

    try:
        # Convert sparse input to dense for SHAP
        dense_input = (
            processed_input.toarray()
            if issparse(processed_input)
            else np.asarray(processed_input)
        )

        # Get transformed feature names
        try:
            feature_names = preprocessor.get_feature_names_out()
        except Exception:
            feature_names = [
                f"Feature_{i}"
                for i in range(dense_input.shape[1])
            ]

        # Select the appropriate SHAP explainer
        if "Logistic Regression" in model_name:

            # Use representative transformed records as background
            required_columns = list(
                preprocessor.feature_names_in_
            )

            background_raw = df[
                required_columns
            ].sample(
                n=min(30, len(df)),
                random_state=42
            )

            background = preprocessor.transform(
                background_raw
            )

            if issparse(background):
                background = background.toarray()

            explainer = shap.LinearExplainer(
                model,
                background
            )

            shap_values = explainer.shap_values(
                dense_input
            )

        else:

            explainer = shap.TreeExplainer(model)

            shap_values = explainer.shap_values(
                dense_input,
                check_additivity=False
            )

        # Handle binary classification SHAP output
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]

        shap_values = shap_values.reshape(-1)

        # Top 12 most influential features
        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "SHAP Value": shap_values
        })

        importance_df["Absolute Importance"] = (
            importance_df["SHAP Value"].abs()
        )

        importance_df = importance_df.nlargest(
            12,
            "Absolute Importance"
        ).sort_values("SHAP Value")

        # Visualization
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.barh(
            importance_df["Feature"],
            importance_df["SHAP Value"]
        )

        ax.set_title(
            f"Top Features — {model_name}"
        )

        ax.set_xlabel(
            "SHAP Value (effect on model output)"
        )

        ax.set_ylabel("Features")

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Positive SHAP values push the model output toward "
            "class 1; negative values push it toward class 0. "
            "For XGBoost and Logistic Regression, values explain "
            "the model's raw output; they are not percentage changes."
        )

        with st.expander("View SHAP feature values"):
            st.dataframe(
                importance_df.sort_values(
                    "Absolute Importance",
                    ascending=False
                )[["Feature", "SHAP Value"]],
                use_container_width=True,
                hide_index=True
            )

    except Exception as error:

        st.warning(
            f"SHAP explanation could not be generated: {error}"
        )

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
# INTERACTIVE RECOMMENDATION PREDICTION
# --------------------------------------------------

st.subheader("Interactive Recommendation Prediction")

st.write(
    "Enter customer, product, and review details to predict "
    "whether the customer would recommend the product."
)

# Valid product combinations from training data
product_mapping = {
    "General": {
        "Bottoms": ["Casual bottoms", "Jeans", "Pants", "Shorts", "Skirts"],
        "Dresses": ["Dresses"],
        "Jackets": ["Jackets", "Outerwear"],
        "Tops": ["Blouses", "Fine gauge", "Knits", "Sweaters"],
        "Trend": ["Trend"]
    },
    "General Petite": {
        "Bottoms": ["Jeans", "Pants", "Skirts"],
        "Dresses": ["Dresses"],
        "Intimate": ["Lounge"],
        "Jackets": ["Jackets", "Outerwear"],
        "Tops": ["Blouses", "Fine gauge", "Knits", "Sweaters"],
        "Trend": ["Trend"]
    },
    "Initmates": {
        "Intimate": [
            "Chemises", "Intimates", "Layering",
            "Legwear", "Lounge", "Sleep", "Swim"
        ]
    }
}

# Load prediction assets
try:
    models, preprocessor, feature_config, analyzer = (
        load_prediction_assets()
    )

    st.success(
        f"{len(models)} pre-trained models loaded successfully."
    )

except Exception as error:
    st.error(f"Unable to load prediction models: {error}")
    st.stop()


# Model selection
st.markdown("### Select Prediction Model")

selected_model_name = st.selectbox(
    "Choose a machine learning model",
    options=list(models.keys()),
    index=2
)

selected_model = models[selected_model_name]

st.caption(
    f"Selected model: {selected_model_name}"
)

show_comparison = st.checkbox(
    "Compare predictions from all six models",
    value=False
)


# Customer and product inputs
st.markdown("### Customer and Product Details")

col1, col2 = st.columns(2)

with col1:
    customer_age = st.slider(
        "Customer Age",
        min_value=18,
        max_value=99,
        value=30
    )

    rating = st.slider(
        "Product Rating",
        min_value=1,
        max_value=5,
        value=4
    )

    category = st.selectbox(
        "Product Category",
        options=list(product_mapping.keys())
    )

    subcategory1_options = list(
        product_mapping[category].keys()
    )

    subcategory1 = st.selectbox(
        "Product Subcategory",
        options=subcategory1_options
    )

with col2:
    subcategory2_options = product_mapping[
        category
    ][subcategory1]

    subcategory2 = st.selectbox(
        "Product Subcategory Detail",
        options=subcategory2_options
    )

    location = st.selectbox(
        "Customer Location",
        options=[
            "Bangalore",
            "Chennai",
            "Gurgaon",
            "Mumbai"
        ]
    )

    channel = st.selectbox(
        "Purchase Channel",
        options=["Mobile", "Web"]
    )


# Review inputs
st.markdown("### Customer Review")

review_title = st.text_input(
    "Review Title",
    placeholder="Example: Beautiful and comfortable dress"
)

review_text = st.text_area(
    "Review Text",
    placeholder="Write the customer's product review here...",
    height=150
)



# --------------------------------------------------
# PREDICTION BUTTON
# --------------------------------------------------

if st.button("Predict Recommendation", type="primary"):

    try:
        # 1. Sentiment Analysis
        sentiment_scores = analyzer.polarity_scores(review_text)

        vader_negative = sentiment_scores["neg"]
        vader_neutral = sentiment_scores["neu"]
        vader_positive = sentiment_scores["pos"]
        vader_compound = sentiment_scores["compound"]

        if vader_compound >= 0.05:
            vader_sentiment_label = "Positive"
        elif vader_compound <= -0.05:
            vader_sentiment_label = "Negative"
        else:
            vader_sentiment_label = "Neutral"

        vader_sentiment_score = vader_compound

        # 2. Age Group
        if customer_age <= 32:
            age_group = 1
        elif customer_age <= 43:
            age_group = 2
        elif customer_age <= 56:
            age_group = 3
        else:
            age_group = 4

        # 3. Combine Review Text
        model_text = review_title + " " + review_text

        # 4. Create Input DataFrame
        input_data = pd.DataFrame([{
            "customer_age": customer_age,
            "rating": rating,
            "vader_negative": vader_negative,
            "vader_neutral": vader_neutral,
            "vader_positive": vader_positive,
            "vader_compound": vader_compound,
            "vader_sentiment_score": vader_sentiment_score,
            "category": category,
            "subcategory1": subcategory1,
            "subcategory2": subcategory2,
            "location": location,
            "channel": channel,
            "age_group": age_group,
            "vader_sentiment_label": vader_sentiment_label,
            "model_text": model_text
        }])

        # 5. Match Training Column Order
        input_data = input_data[
            list(preprocessor.feature_names_in_)
        ]

        # 6. Transform Input
        processed_input = preprocessor.transform(input_data)

        # 7. Selected Model Prediction
        prediction = selected_model.predict(processed_input)[0]
        probabilities = selected_model.predict_proba(processed_input)[0]

        classes = list(selected_model.classes_)
        class_1_index = classes.index(1)
        class_0_index = classes.index(0)

        recommendation_probability = probabilities[class_1_index] * 100
        confidence = max(probabilities) * 100

        # 8. Display Prediction
        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Prediction: Customer is likely to recommend this product.")
        else:
            st.warning("Prediction: Customer is unlikely to recommend this product.")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Recommendation Probability",
                f"{recommendation_probability:.2f}%"
            )

        with col2:
            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

        # 9. Class Probability Chart
        probability_df = pd.DataFrame({
            "Class": ["Not Recommended (0)", "Recommended (1)"],
            "Probability (%)": [
                probabilities[class_0_index] * 100,
                probabilities[class_1_index] * 100
            ]
        })

        st.markdown("### Class Probabilities")
        st.bar_chart(
            probability_df,
            x="Class",
            y="Probability (%)"
        )

        # 10. Compare All Models
        if show_comparison:

            comparison_results = []

            for model_name, model in models.items():

                model_prediction = model.predict(processed_input)[0]
                model_probabilities = model.predict_proba(processed_input)[0]

                model_classes = list(model.classes_)
                positive_index = model_classes.index(1)

                comparison_results.append({
                    "Model": model_name,
                    "Prediction": (
                        "Recommended"
                        if model_prediction == 1
                        else "Not Recommended"
                    ),
                    "Recommendation Probability (%)":
                        round(model_probabilities[positive_index] * 100, 2),
                    "Confidence (%)":
                        round(max(model_probabilities) * 100, 2)
                })

            comparison_df = pd.DataFrame(comparison_results)

            st.markdown("### Comparison of All Six Models")
            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

        # 11. SHAP Explanation
        display_shap_explanation(
            selected_model,
            selected_model_name,
            processed_input,
            preprocessor,
            df
        )

        # 12. Input Details
        with st.expander("View Prediction Details"):

            st.write("Input Features:")
            st.dataframe(input_data, use_container_width=True)

            st.write("Processed Input Shape:", processed_input.shape)

            st.write("VADER Sentiment Scores:")
            st.json(sentiment_scores)

            st.write("Age Group:", age_group)

        st.caption(
            "Note: Prediction confidence is the model's highest class probability. "
            "It is not necessarily a calibrated measure of certainty."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")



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
