
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from pathlib import Path
from nltk.sentiment import SentimentIntensityAnalyzer


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
d
st.title("CSV Batch Prediction")
st.caption(
    "Upload customer review data, validate records, "
    "explore the dataset and predict product recommendations."
)

st.divider()


# --------------------------------------------------
# REQUIRED COLUMNS
# --------------------------------------------------

REQUIRED_COLUMNS = [
    "customer_age",
    "rating",
    "category",
    "subcategory1",
    "subcategory2",
    "location",
    "channel",
    "review_title",
    "review_text"
]


# --------------------------------------------------
# LOAD MODEL ASSETS
# --------------------------------------------------

@st.cache_resource
def load_assets():

    model_dir = Path("saved_models")

    models = {
        "Baseline XGBoost": joblib.load(
            model_dir / "baseline_xgb_model.pkl"
        ),
        "Tuned XGBoost": joblib.load(
            model_dir / "tuned_xgb_model.pkl"
        ),
        "Bayesian XGBoost": joblib.load(
            model_dir / "bayesian_xgb_model.pkl"
        ),
        "Logistic Regression (L1)": joblib.load(
            model_dir / "logistic_regression_l1.pkl"
        ),
        "Logistic Regression (L2)": joblib.load(
            model_dir / "logistic_regression_l2.pkl"
        ),
        "Random Forest": joblib.load(
            model_dir / "random_forest_best.pkl"
        )
    }

    preprocessor = joblib.load(
        model_dir / "preprocessor.pkl"
    )

    analyzer = SentimentIntensityAnalyzer()

    return models, preprocessor, analyzer


try:
    models, preprocessor, analyzer = load_assets()

except Exception as e:
    st.error(f"Unable to load model assets: {e}")
    st.stop()


# --------------------------------------------------
# CSV UPLOAD
# --------------------------------------------------

st.subheader("1. Upload CSV File")

uploaded_file = st.file_uploader(
    "Choose a customer review CSV file",
    type=["csv"],
    help="Upload a CSV containing the 9 required input columns."
)

if uploaded_file is None:

    st.info("Upload a CSV file to begin batch prediction.")

    with st.expander("View required CSV columns"):
        st.write(REQUIRED_COLUMNS)

    st.stop()


# --------------------------------------------------
# READ CSV
# --------------------------------------------------

try:
    df = pd.read_csv(uploaded_file)

except Exception as e:
    st.error(f"Unable to read CSV file: {e}")
    st.stop()


if df.empty:
    st.error("The uploaded CSV is empty.")
    st.stop()


# Remove accidental spaces from column names
df.columns = df.columns.str.strip()


# --------------------------------------------------
# VALIDATE REQUIRED COLUMNS
# --------------------------------------------------

missing_columns = [
    col for col in REQUIRED_COLUMNS
    if col not in df.columns
]

if missing_columns:

    st.error("Required columns are missing.")

    st.write("Missing columns:", missing_columns)

    st.write("Required columns:", REQUIRED_COLUMNS)

    st.stop()


st.success("CSV file uploaded and required columns verified.")


# --------------------------------------------------
# DATA CLEANING AND VALIDATION
# --------------------------------------------------

df = df.copy()

original_rows = len(df)

# Numeric conversion
df["customer_age"] = pd.to_numeric(
    df["customer_age"],
    errors="coerce"
)

df["rating"] = pd.to_numeric(
    df["rating"],
    errors="coerce"
)

# Identify invalid numeric values
invalid_age = (
    df["customer_age"].notna()
    & ~df["customer_age"].between(0, 120)
)

invalid_rating = (
    df["rating"].notna()
    & ~df["rating"].between(1, 5)
)

invalid_age_count = int(invalid_age.sum())
invalid_rating_count = int(invalid_rating.sum())

# Convert invalid values to missing values
df.loc[invalid_age, "customer_age"] = np.nan
df.loc[invalid_rating, "rating"] = np.nan

# Clean text columns
text_columns = [
    "category",
    "subcategory1",
    "subcategory2",
    "location",
    "channel",
    "review_title",
    "review_text"
]

for col in text_columns:

    df[col] = (
        df[col]
        .fillna("")
        .astype(str)
        .str.strip()
    )

# Detect duplicate rows
duplicate_count = int(df.duplicated().sum())

st.subheader("2. Data Validation")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", original_rows)
col2.metric("Duplicate Records", duplicate_count)
col3.metric("Invalid Ages", invalid_age_count)
col4.metric("Invalid Ratings", invalid_rating_count)

if invalid_age_count or invalid_rating_count:

    st.warning(
        "Invalid age or rating values were converted to missing values. "
        "The trained preprocessing pipeline will handle missing values "
        "if its imputers support them."
    )

# Allow duplicate removal
remove_duplicates = st.checkbox(
    "Remove duplicate records before prediction",
    value=True
)

if remove_duplicates:
    df = df.drop_duplicates().reset_index(drop=True)

st.write(
    f"Records available after duplicate handling: **{len(df)}**"
)

# Missing value report
missing_report = (
    df[REQUIRED_COLUMNS]
    .isnull()
    .sum()
    .reset_index()
)

missing_report.columns = ["Column", "Missing Values"]

# Empty text and categorical values are also treated as missing
for col in text_columns:
    missing_report.loc[
        missing_report["Column"] == col,
        "Missing Values"
    ] = int(df[col].eq("").sum())

st.write("Missing-value report")

st.dataframe(
    missing_report,
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# DATASET PREVIEW
# --------------------------------------------------

st.subheader("3. Dataset Preview")

st.write("First 10 records")

st.dataframe(
    df.head(10),
    use_container_width=True
)

st.caption(
    "Missing age and rating values are not filled with invented values. "
    "They are passed to the trained preprocessing pipeline."
)


# --------------------------------------------------
# SUMMARY STATISTICS
# --------------------------------------------------

st.subheader("4. Summary Statistics")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Rows", len(df))
m2.metric("Columns", len(df.columns))

m3.metric(
    "Average Age",
    f"{df['customer_age'].mean():.1f}"
    if df["customer_age"].notna().any()
    else "N/A"
)

m4.metric(
    "Average Rating",
    f"{df['rating'].mean():.2f}"
    if df["rating"].notna().any()
    else "N/A"
)

with st.expander("View numeric summary"):

    st.dataframe(
        df[["customer_age", "rating"]].describe(),
        use_container_width=True
    )


# --------------------------------------------------
# DATA VISUALIZATIONS
# --------------------------------------------------

st.subheader("5. Data Visualizations")

chart1, chart2 = st.columns(2)

with chart1:

    rating_data = (
        df["rating"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    rating_data.columns = ["Rating", "Count"]

    fig = px.bar(
        rating_data,
        x="Rating",
        y="Count",
        title="Customer Rating Distribution",
        text="Count"
    )

    st.plotly_chart(fig, use_container_width=True)


with chart2:

    category_data = (
        df["category"]
        .replace("", "Missing")
        .value_counts()
        .reset_index()
    )

    category_data.columns = ["Category", "Count"]

    fig = px.bar(
        category_data.head(10),
        x="Category",
        y="Count",
        title="Top Product Categories",
        text="Count"
    )

    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# MODEL SELECTION
# --------------------------------------------------

st.divider()

st.subheader("6. Generate Batch Predictions")

selected_model_name = st.selectbox(
    "Select prediction model",
    list(models.keys()),
    index=list(models.keys()).index("Bayesian XGBoost")
)

st.caption(
    "Predictions will use the selected trained model "
    "and the original saved preprocessing pipeline."
)


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

def prepare_features(data):

    result = data.copy()

    # VADER sentiment analysis
    sentiment_results = [
        analyzer.polarity_scores(text)
        for text in result["review_text"]
    ]

    result["vader_negative"] = [
        score["neg"] for score in sentiment_results
    ]

    result["vader_neutral"] = [
        score["neu"] for score in sentiment_results
    ]

    result["vader_positive"] = [
        score["pos"] for score in sentiment_results
    ]

    result["vader_compound"] = [
        score["compound"] for score in sentiment_results
    ]

    result["vader_sentiment_score"] = (
        result["vader_compound"]
    )

    # VADER sentiment label
    result["vader_sentiment_label"] = np.select(
        [
            result["vader_compound"] >= 0.05,
            result["vader_compound"] <= -0.05
        ],
        [
            "Positive",
            "Negative"
        ],
        default="Neutral"
    )

    # Age group
    result["age_group"] = np.select(
        [
            result["customer_age"] <= 32,
            result["customer_age"].between(33, 43),
            result["customer_age"].between(44, 56),
            result["customer_age"] > 56
        ],
        [1, 2, 3, 4],
        default=np.nan
    )

    # Combine review title and review text
    result["model_text"] = (
        result["review_title"] + " " + result["review_text"]
    )

    # Exact feature order expected by the preprocessor
    feature_columns = list(preprocessor.feature_names_in_)

    return result[feature_columns]


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button(
    "Generate Predictions",
    type="primary",
    use_container_width=True
):

    try:

        if len(df) == 0:
            st.error("No records available for prediction.")
            st.stop()

        # Feature engineering
        X = prepare_features(df)

        # Preprocessing
        X_transformed = preprocessor.transform(X)

        # Selected model
        model = models[selected_model_name]

        # Predictions
        predictions = model.predict(X_transformed)

        # Prediction probabilities
        if not hasattr(model, "predict_proba"):
            st.error(
                "The selected model does not support probability prediction."
            )
            st.stop()

        probabilities = model.predict_proba(X_transformed)

        # Find probability of class 1
        positive_class_index = list(model.classes_).index(1)

        recommendation_probability = (
            probabilities[:, positive_class_index] * 100
        )

        # Attach predictions
        results = df.copy()

        results["recommendation_prediction"] = np.where(
            predictions == 1,
            "Recommended",
            "Not Recommended"
        )

        results["recommendation_probability"] = (
            recommendation_probability.round(2)
        )

        results["prediction_model"] = selected_model_name

        # Display results
        st.session_state["csv_prediction_results"] = results

        st.success("Batch predictions generated successfully!")

    except Exception as e:

        st.error(f"Prediction failed: {e}")

        st.exception(e)


# --------------------------------------------------
# DISPLAY PREDICTION RESULTS
# --------------------------------------------------

if "csv_prediction_results" in st.session_state:

    results = st.session_state["csv_prediction_results"]

    st.divider()

    st.subheader("7. Prediction Results")

    total = len(results)

    recommended = int(
        (results["recommendation_prediction"] == "Recommended").sum()
    )

    not_recommended = total - recommended

    p1, p2, p3 = st.columns(3)

    p1.metric("Total Predictions", total)

    p2.metric("Recommended", recommended)

    p3.metric("Not Recommended", not_recommended)

    # Prediction distribution
    prediction_counts = (
        results["recommendation_prediction"]
        .value_counts()
        .reset_index()
    )

    prediction_counts.columns = ["Prediction", "Count"]

    fig = px.pie(
        prediction_counts,
        names="Prediction",
        values="Count",
        title="Recommendation Prediction Distribution",
        hole=0.45
    )

    st.plotly_chart(fig, use_container_width=True)

    # Full prediction table
    st.write("Complete Prediction Table")

    st.dataframe(
        results,
        use_container_width=True
    )

    # Download predictions
    csv_data = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Prediction Results",
        data=csv_data,
        file_name="customer_recommendation_predictions.csv",
        mime="text/csv",
        use_container_width=True
    )
