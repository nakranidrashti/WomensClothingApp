
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from nltk.sentiment import SentimentIntensityAnalyzer
from utils.data_loader import load_data


# --------------------------------------------------
# LOAD TRAINED MODEL AND PREPROCESSOR
# --------------------------------------------------

@st.cache_resource
def load_prediction_assets():

    app_folder = Path(__file__).resolve().parents[1]
    model_folder = app_folder / "saved_models"

    model = joblib.load(
        model_folder / "bayesian_xgb_model.pkl"
    )

    preprocessor = joblib.load(
        model_folder / "preprocessor.pkl"
    )

    feature_config = joblib.load(
        model_folder / "feature_config.pkl"
    )

    analyzer = SentimentIntensityAnalyzer()

    return model, preprocessor, feature_config, analyzer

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
    model, preprocessor, feature_config, analyzer = (
        load_prediction_assets()
    )

    st.success("Bayesian XGBoost model loaded successfully.")

except Exception as error:
    st.error(f"Unable to load prediction model: {error}")
    st.stop()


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


# Prediction button
if st.button(
    "Predict Recommendation",
    type="primary",
    use_container_width=True
):

    if not review_text.strip():
        st.warning("Please enter review text before predicting.")

    else:

        try:
            # ------------------------------------------
            # VADER SENTIMENT FEATURES
            # ------------------------------------------

            vader_scores = analyzer.polarity_scores(
                review_text
            )

            vader_negative = vader_scores["neg"]
            vader_neutral = vader_scores["neu"]
            vader_positive = vader_scores["pos"]
            vader_compound = vader_scores["compound"]

            vader_sentiment_score = (
                vader_compound + 1
            ) / 2

            if vader_compound >= 0.05:
                vader_sentiment_label = "Positive"

            elif vader_compound <= -0.05:
                vader_sentiment_label = "Negative"

            else:
                vader_sentiment_label = "Neutral"


            # ------------------------------------------
            # AGE GROUP
            # ------------------------------------------

            if customer_age <= 32:
                age_group = "Age Group 1"

            elif customer_age <= 43:
                age_group = "Age Group 2"

            elif customer_age <= 56:
                age_group = "Age Group 3"

            else:
                age_group = "Age Group 4"


            # ------------------------------------------
            # MODEL TEXT
            # ------------------------------------------

            model_text = (
                review_title.strip()
                + " "
                + review_text.strip()
            ).strip()


            # ------------------------------------------
            # PREPARE RAW MODEL INPUT
            # ------------------------------------------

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

            # Keep exact training feature order
            input_data = input_data[
                preprocessor.feature_names_in_
            ]


            # ------------------------------------------
            # PREPROCESS INPUT
            # ------------------------------------------

            processed_input = preprocessor.transform(
                input_data
            )


            # ------------------------------------------
            # MODEL PREDICTION
            # ------------------------------------------

            prediction = model.predict(
                processed_input
            )[0]

            probabilities = model.predict_proba(
                processed_input
            )[0]

            class_index = list(model.classes_).index(1)

            recommendation_probability = (
                probabilities[class_index] * 100
            )


            # ------------------------------------------
            # DISPLAY RESULT
            # ------------------------------------------

            st.divider()

            st.markdown("### Prediction Result")

            if int(prediction) == 1:

                st.success(
                    "Prediction: Customer is likely to recommend "
                    "this product."
                )

            else:

                st.warning(
                    "Prediction: Customer is unlikely to recommend "
                    "this product."
                )

            col1, col2 = st.columns(2)

            col1.metric(
                "Recommendation Probability",
                f"{recommendation_probability:.2f}%"
            )

            col2.metric(
                "Predicted Class",
                "Recommended" if int(prediction) == 1
                else "Not Recommended"
            )

            st.progress(
                float(recommendation_probability / 100)
            )

            with st.expander("View generated model features"):

                st.dataframe(
                    input_data.T.rename(
                        columns={0: "Input Value"}
                    ),
                    use_container_width=True
                )

                st.write(
                    "Processed feature shape:",
                    processed_input.shape
                )

                st.write(
                    "VADER sentiment:",
                    vader_sentiment_label
                )

                st.write(
                    "Age group:",
                    age_group
                )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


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
