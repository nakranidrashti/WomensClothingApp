
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy import stats

from utils.data_loader import load_data


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("Statistical Analysis")
st.caption(
    "Examine descriptive statistics, correlations, "
    "and statistical relationships in customer feedback."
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
# DESCRIPTIVE STATISTICS
# --------------------------------------------------

st.subheader("Descriptive Statistics")

numeric_df = df.select_dtypes(include=np.number)

if not numeric_df.empty:

    descriptive_stats = numeric_df.describe().T.reset_index()

    descriptive_stats = descriptive_stats.rename(
        columns={"index": "Feature"}
    )

    st.dataframe(
        descriptive_stats.round(3),
        use_container_width=True,
        hide_index=True
    )

else:
    st.warning("No numerical columns found.")


st.divider()


# --------------------------------------------------
# RATING STATISTICS
# --------------------------------------------------

st.subheader("Rating Statistics")

if "rating" in df.columns:

    rating = df["rating"].dropna()

    if not rating.empty:

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Mean", f"{rating.mean():.3f}")
        col2.metric("Median", f"{rating.median():.3f}")
        col3.metric("Mode", f"{rating.mode().iloc[0]:.3f}")
        col4.metric("Standard Deviation", f"{rating.std():.3f}")

        skewness = stats.skew(rating)
        kurtosis = stats.kurtosis(rating)

        col5, col6 = st.columns(2)

        col5.metric("Skewness", f"{skewness:.3f}")
        col6.metric("Kurtosis", f"{kurtosis:.3f}")

        fig = px.histogram(
            df,
            x="rating",
            nbins=5,
            color_discrete_sequence=["#635BDB"],
            template="plotly_white"
        )

        fig.update_layout(
            title="Rating Frequency Distribution",
            xaxis_title="Rating",
            yaxis_title="Frequency"
        )

        st.plotly_chart(fig, use_container_width=True)


st.divider()


# --------------------------------------------------
# CORRELATION ANALYSIS
# --------------------------------------------------

st.subheader("Correlation Analysis")

if len(numeric_df.columns) >= 2:

    correlation_matrix = numeric_df.corr()

    fig_corr = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        template="plotly_white"
    )

    fig_corr.update_layout(
        title="Numerical Feature Correlation Matrix"
    )

    st.plotly_chart(
        fig_corr,
        use_container_width=True
    )

else:
    st.info("At least two numerical features are required.")


st.divider()


# --------------------------------------------------
# AGE AND RATING RELATIONSHIP
# --------------------------------------------------

st.subheader("Customer Age vs Rating")

required_columns = {"customer_age", "rating"}

if required_columns.issubset(df.columns):

    relationship_data = df[
        ["customer_age", "rating"]
    ].dropna()

    if len(relationship_data) >= 2:

        pearson_r, pearson_p = stats.pearsonr(
            relationship_data["customer_age"],
            relationship_data["rating"]
        )

        spearman_r, spearman_p = stats.spearmanr(
            relationship_data["customer_age"],
            relationship_data["rating"]
        )

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Pearson Correlation**")
            st.metric("Correlation Coefficient", f"{pearson_r:.4f}")
            st.write(f"P-value: `{pearson_p:.6g}`")

        with col2:
            st.markdown("**Spearman Correlation**")
            st.metric("Correlation Coefficient", f"{spearman_r:.4f}")
            st.write(f"P-value: `{spearman_p:.6g}`")

        fig_relationship = px.scatter(
            relationship_data,
            x="customer_age",
            y="rating",
            opacity=0.25,
            trendline="ols",
            color_discrete_sequence=["#635BDB"],
            template="plotly_white"
        )

        fig_relationship.update_layout(
            xaxis_title="Customer Age",
            yaxis_title="Rating"
        )

        st.plotly_chart(
            fig_relationship,
            use_container_width=True
        )

        st.caption(
            "Correlation indicates association, not causation. "
            "A small p-value does not necessarily indicate a "
            "strong relationship."
        )

    else:
        st.info("Insufficient valid observations for correlation.")

else:
    st.info("Customer age or rating column is unavailable.")


st.divider()


# --------------------------------------------------
# AGE AND RECOMMENDATION RELATIONSHIP
# --------------------------------------------------

st.subheader("Customer Age vs Recommendation")

if {"customer_age", "recommend_flag"}.issubset(df.columns):

    age_recommendation = df[
        ["customer_age", "recommend_flag"]
    ].dropna()

    if not age_recommendation.empty:

        age_recommendation["Recommendation"] = (
            age_recommendation["recommend_flag"]
            .map({
                1: "Recommended",
                0: "Not Recommended",
                True: "Recommended",
                False: "Not Recommended"
            })
        )

        recommendation_by_age = (
            age_recommendation
            .groupby("Recommendation", observed=True)["customer_age"]
            .agg(["count", "mean", "median"])
            .reset_index()
        )

        recommendation_by_age.columns = [
            "Recommendation",
            "Review Count",
            "Average Age",
            "Median Age"
        ]

        st.dataframe(
            recommendation_by_age.round(2),
            use_container_width=True,
            hide_index=True
        )

        fig_age_rec = px.box(
            age_recommendation,
            x="Recommendation",
            y="customer_age",
            color="Recommendation",
            template="plotly_white"
        )

        fig_age_rec.update_layout(
            xaxis_title="Recommendation Status",
            yaxis_title="Customer Age",
            showlegend=False
        )

        st.plotly_chart(
            fig_age_rec,
            use_container_width=True
        )

else:
    st.info("Required columns are unavailable.")


st.divider()

st.caption(
    "Clothing Intelligence | Statistical Analysis"
)
