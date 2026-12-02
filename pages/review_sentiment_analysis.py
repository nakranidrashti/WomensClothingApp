
import streamlit as st
import pandas as pd
import plotly.express as px
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from utils.data_loader import load_data


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.title("Review Sentiment Analysis")

st.caption(
    "Analyze customer sentiment using a fine-tuned "
    "DistilBERT transformer model."
)

st.divider()


# ==================================================
# PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "saved_data"
    / "DistilBERT_Womens_Sentiment"
)


# ==================================================
# LOAD DATASET
# ==================================================

try:

    df = load_data()

except Exception as error:

    st.error(f"Unable to load dataset: {error}")
    st.stop()


# ==================================================
# VALIDATE REQUIRED COLUMNS
# ==================================================

required_columns = [
    "sentiment_target",
    "review_title",
    "review_text",
    "category",
    "rating"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(
        f"Required dataset columns are missing: {missing_columns}"
    )

    st.stop()


# ==================================================
# CLEAN SENTIMENT DATA
# ==================================================

sentiment_df = df.copy()

sentiment_df["sentiment_target"] = (
    sentiment_df["sentiment_target"]
    .astype("string")
    .str.strip()
    .str.title()
)

valid_labels = [
    "Negative",
    "Neutral",
    "Positive"
]

sentiment_df = sentiment_df[
    sentiment_df["sentiment_target"].isin(valid_labels)
].copy()

sentiment_df["rating"] = pd.to_numeric(
    sentiment_df["rating"],
    errors="coerce"
)

sentiment_df["category"] = (
    sentiment_df["category"]
    .fillna("Unknown")
    .astype(str)
)

if sentiment_df.empty:

    st.error("No valid sentiment records were found.")
    st.stop()


# ==================================================
# SENTIMENT DISTRIBUTION
# ==================================================

st.subheader("Overall Sentiment Distribution")

sentiment_order = [
    "Positive",
    "Neutral",
    "Negative"
]

sentiment_counts = (
    sentiment_df["sentiment_target"]
    .value_counts()
    .reindex(sentiment_order, fill_value=0)
)

total_reviews = len(sentiment_df)

positive_count = sentiment_counts["Positive"]
neutral_count = sentiment_counts["Neutral"]
negative_count = sentiment_counts["Negative"]


# ==================================================
# KEY METRICS
# ==================================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Reviews",
    f"{total_reviews:,}"
)

col2.metric(
    "Positive Reviews",
    f"{positive_count:,}",
    f"{positive_count / total_reviews * 100:.2f}%"
)

col3.metric(
    "Neutral Reviews",
    f"{neutral_count:,}",
    f"{neutral_count / total_reviews * 100:.2f}%"
)

col4.metric(
    "Negative Reviews",
    f"{negative_count:,}",
    f"{negative_count / total_reviews * 100:.2f}%"
)


# ==================================================
# OVERALL SENTIMENT CHART
# ==================================================

sentiment_chart_data = pd.DataFrame({
    "Sentiment": sentiment_counts.index,
    "Reviews": sentiment_counts.values
})

fig_sentiment = px.pie(
    sentiment_chart_data,
    names="Sentiment",
    values="Reviews",
    hole=0.55,
    color="Sentiment",
    color_discrete_map={
        "Positive": "#16A34A",
        "Neutral": "#EAB308",
        "Negative": "#DC2626"
    },
    template="plotly_white"
)

fig_sentiment.update_traces(
    textinfo="percent+label",
    hovertemplate=(
        "%{label}<br>"
        "Reviews: %{value:,}<br>"
        "Share: %{percent}"
        "<extra></extra>"
    )
)

fig_sentiment.update_layout(
    showlegend=True,
    margin=dict(t=25, b=25, l=25, r=25)
)

st.plotly_chart(
    fig_sentiment,
    use_container_width=True
)


st.divider()


# ==================================================
# CATEGORY-WISE SENTIMENT ANALYSIS
# ==================================================

st.subheader("Category-wise Sentiment Analysis")

category_sentiment = (
    sentiment_df
    .groupby(
        ["category", "sentiment_target"]
    )
    .size()
    .reset_index(name="Review Count")
)

fig_category = px.bar(
    category_sentiment,
    x="category",
    y="Review Count",
    color="sentiment_target",
    barmode="stack",
    category_orders={
        "sentiment_target": sentiment_order
    },
    color_discrete_map={
        "Positive": "#16A34A",
        "Neutral": "#EAB308",
        "Negative": "#DC2626"
    },
    template="plotly_white"
)

fig_category.update_layout(
    xaxis_title="Product Category",
    yaxis_title="Number of Reviews",
    legend_title="Sentiment",
    xaxis_tickangle=-25
)

st.plotly_chart(
    fig_category,
    use_container_width=True
)


st.divider()


# ==================================================
# RATING-WISE SENTIMENT ANALYSIS
# ==================================================

st.subheader("Rating-wise Sentiment Analysis")

rating_sentiment = (
    sentiment_df
    .dropna(subset=["rating"])
    .groupby(["rating", "sentiment_target"])
    .size()
    .reset_index(name="Review Count")
)

fig_rating = px.bar(
    rating_sentiment,
    x="rating",
    y="Review Count",
    color="sentiment_target",
    barmode="stack",
    category_orders={
        "sentiment_target": sentiment_order
    },
    color_discrete_map={
        "Positive": "#16A34A",
        "Neutral": "#EAB308",
        "Negative": "#DC2626"
    },
    template="plotly_white"
)

fig_rating.update_layout(
    xaxis_title="Product Rating",
    yaxis_title="Number of Reviews",
    legend_title="Sentiment"
)

st.plotly_chart(
    fig_rating,
    use_container_width=True
)


st.divider()


# ==================================================
# LOAD DISTILBERT MODEL
# ==================================================

@st.cache_resource(show_spinner="Loading DistilBERT model...")
def load_sentiment_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model directory not found: {MODEL_PATH}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model.eval()

    return tokenizer, model


# ==================================================
# SENTIMENT PREDICTION FUNCTION
# ==================================================

def predict_sentiment(text, tokenizer, model):

    if not text or not text.strip():

        raise ValueError("Please enter review text.")

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    with torch.inference_mode():

        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )[0]

    predicted_id = torch.argmax(
        probabilities
    ).item()

    id2label = model.config.id2label

    sentiment = id2label.get(
        predicted_id,
        id2label.get(str(predicted_id))
    )

    confidence = (
        probabilities[predicted_id].item() * 100
    )

    probability_data = {
        id2label.get(i, id2label.get(str(i))):
        probabilities[i].item() * 100
        for i in range(len(probabilities))
    }

    return {
        "sentiment": sentiment,
        "confidence": confidence,
        "probabilities": probability_data
    }


# ==================================================
# CUSTOM REVIEW SENTIMENT ANALYSIS
# ==================================================

st.header("Analyze Your Own Review")

st.caption(
    "Enter a review title and review text to predict "
    "its sentiment using your fine-tuned DistilBERT model."
)

with st.form("sentiment_prediction_form"):

    review_title = st.text_input(
        "Review Title",
        placeholder="Example: Amazing dress!"
    )

    review_text = st.text_area(
        "Review Text",
        placeholder="Write your product review here...",
        height=150
    )

    analyze_button = st.form_submit_button(
        "Analyze Sentiment",
        use_container_width=True
    )


# ==================================================
# DISPLAY PREDICTION
# ==================================================

if analyze_button:

    combined_text = (
        f"{review_title.strip()} {review_text.strip()}"
    ).strip()

    if not combined_text:

        st.warning("Please enter a review title or review text.")

    else:

        try:

            tokenizer, model = load_sentiment_model()

            with st.spinner("Analyzing review..."):

                result = predict_sentiment(
                    combined_text,
                    tokenizer,
                    model
                )

            st.divider()

            st.subheader("Prediction Result")

            sentiment = result["sentiment"]
            confidence = result["confidence"]

            if sentiment == "Positive":

                st.success(
                    f"Predicted Sentiment: {sentiment}"
                )

            elif sentiment == "Negative":

                st.error(
                    f"Predicted Sentiment: {sentiment}"
                )

            else:

                st.warning(
                    f"Predicted Sentiment: {sentiment}"
                )

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Sentiment",
                sentiment
            )

            col2.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

            # --------------------------------------
            # CLASS PROBABILITIES
            # --------------------------------------

            st.subheader("Sentiment Probability Distribution")

            probability_df = pd.DataFrame({
                "Sentiment": list(
                    result["probabilities"].keys()
                ),
                "Probability": list(
                    result["probabilities"].values()
                )
            })

            fig_probability = px.bar(
                probability_df,
                x="Sentiment",
                y="Probability",
                color="Sentiment",
                text_auto=".2f",
                color_discrete_map={
                    "Positive": "#16A34A",
                    "Neutral": "#EAB308",
                    "Negative": "#DC2626"
                },
                template="plotly_white"
            )

            fig_probability.update_layout(
                xaxis_title="Sentiment Class",
                yaxis_title="Probability (%)",
                yaxis_range=[0, 100],
                showlegend=False
            )

            st.plotly_chart(
                fig_probability,
                use_container_width=True
            )

            # --------------------------------------
            # CONFIDENCE INTERPRETATION
            # --------------------------------------

            if confidence < 60:

                st.warning(
                    "Low confidence prediction. "
                    "Please review this result manually."
                )

            elif confidence < 80:

                st.info(
                    "Moderate confidence prediction."
                )

            else:

                st.success(
                    "High confidence prediction."
                )

            st.caption(
                "Confidence represents the model's predicted "
                "class probability; it is not a guarantee "
                "that the prediction is correct."
            )

        except Exception as error:

            st.error(
                f"Unable to analyze sentiment: {error}"
            )


# ==================================================
# MODEL INFORMATION
# ==================================================

st.divider()

with st.expander("About the Sentiment Analysis Model"):

    st.write(
        """
        **Model:** Fine-tuned DistilBERT

        **Architecture:** Transformer Encoder

        **Task:** Three-class sentiment classification

        **Classes:** Negative, Neutral and Positive

        **Inference:** Local CPU-based prediction

        **Held-out Test Accuracy:** 85.87%

        **Label Generation:** Rating-based proxy labels

        **Label Mapping:**
        - Ratings 1–2: Negative
        - Rating 3: Neutral
        - Ratings 4–5: Positive

        **Limitation:** The model predicts rating-derived sentiment
        classes and may not always capture mixed or nuanced
        emotions expressed in customer reviews.

        **Training Environment:** Google Colab with NVIDIA T4 GPU

        The model is loaded locally and cached to avoid
        loading its weights on every Streamlit rerun.
        """
    )
