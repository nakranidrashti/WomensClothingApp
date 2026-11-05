
import streamlit as st
import pandas as pd
import plotly.express as px

from utils.data_loader import load_data


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("Exploratory Data Analysis")
st.caption(
    "Discover patterns, distributions, and relationships "
    "within customer reviews."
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
# FILTERS AND INTERACTIVE WIDGETS
# --------------------------------------------------

st.subheader("Interactive Analysis Filters")


# Callback function
def record_filter_interaction():
    st.session_state["filter_interactions"] = (
        st.session_state.get("filter_interactions", 0) + 1
    )


if "filter_interactions" not in st.session_state:
    st.session_state["filter_interactions"] = 0


filtered_df = df.copy()

filter_col1, filter_col2 = st.columns(2)


# 1. CATEGORY DROPDOWN

if "category" in df.columns:

    categories = sorted(
        df["category"].dropna().unique().tolist()
    )

    with filter_col1:
        selected_category = st.selectbox(
            "Select Product Category",
            options=["All Categories"] + categories,
            key="eda_category",
            on_change=record_filter_interaction
        )

    if selected_category != "All Categories":
        filtered_df = filtered_df[
            filtered_df["category"] == selected_category
        ]


# 2. CHANNEL DROPDOWN

if "channel" in df.columns:

    channels = sorted(
        df["channel"].dropna().unique().tolist()
    )

    with filter_col2:
        selected_channel = st.selectbox(
            "Select Review Channel",
            options=["All Channels"] + channels,
            key="eda_channel",
            on_change=record_filter_interaction
        )

    if selected_channel != "All Channels":
        filtered_df = filtered_df[
            filtered_df["channel"] == selected_channel
        ]


# 3. RATING SLIDER

if "rating" in df.columns:

    rating_values = pd.to_numeric(
        df["rating"], errors="coerce"
    ).dropna()

    if not rating_values.empty:

        min_rating = int(rating_values.min())
        max_rating = int(rating_values.max())

        selected_rating = st.slider(
            "Select Rating Range",
            min_value=min_rating,
            max_value=max_rating,
            value=(min_rating, max_rating),
            key="eda_rating",
            on_change=record_filter_interaction
        )

        filtered_df = filtered_df[
            pd.to_numeric(
                filtered_df["rating"], errors="coerce"
            ).between(
                selected_rating[0],
                selected_rating[1]
            )
        ]


# 4. CUSTOMER AGE SLIDER

if "customer_age" in df.columns:

    age_values = pd.to_numeric(
        df["customer_age"], errors="coerce"
    ).dropna()

    if not age_values.empty:

        min_age = int(age_values.min())
        max_age = int(age_values.max())

        selected_age = st.slider(
            "Select Customer Age Range",
            min_value=min_age,
            max_value=max_age,
            value=(min_age, max_age),
            key="eda_age",
            on_change=record_filter_interaction
        )

        filtered_df = filtered_df[
            pd.to_numeric(
                filtered_df["customer_age"], errors="coerce"
            ).between(
                selected_age[0],
                selected_age[1]
            )
        ]


# 5. REVIEW TEXT INPUT

review_column = next(
    (
        col for col in ["review_text", "review_title"]
        if col in df.columns
    ),
    None
)

if review_column:

    search_query = st.text_input(
        "Search Reviews by Keyword",
        placeholder="Example: comfortable, dress, quality...",
        key="eda_review_search",
        on_change=record_filter_interaction
    )

    if search_query.strip():

        filtered_df = filtered_df[
            filtered_df[review_column]
            .astype(str)
            .str.contains(
                search_query.strip(),
                case=False,
                na=False,
                regex=False
            )
        ]


# 6. FILTER RESULTS


st.info(
    f"Showing **{len(filtered_df):,}** records "
    f"out of **{len(df):,}** total records."
)

st.caption(
    f"Filter interactions: "
    f"{st.session_state['filter_interactions']}"
)



# --------------------------------------------------
# RATING ANALYSIS
# --------------------------------------------------

st.subheader("Customer Rating Analysis")

col1, col2 = st.columns(2)

with col1:

    st.markdown("**Rating Distribution**")

    if "rating" in filtered_df.columns:

        rating_data = (
            filtered_df["rating"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        rating_data.columns = ["Rating", "Count"]

        fig = px.bar(
            rating_data,
            x="Rating",
            y="Count",
            color="Rating",
            color_continuous_scale="Purples",
            template="plotly_white",
            text="Count"
        )

        fig.update_layout(
            showlegend=False,
            coloraxis_showscale=False,
            xaxis_title="Rating",
            yaxis_title="Number of Reviews"
        )

        fig.update_traces(textposition="outside")

        st.plotly_chart(fig, use_container_width=True)

with col2:

    st.markdown("**Rating Distribution by Category**")

    if {"category", "rating"}.issubset(filtered_df.columns):

        fig = px.box(
            filtered_df,
            x="category",
            y="rating",
            color="category",
            template="plotly_white"
        )

        fig.update_layout(
            showlegend=False,
            xaxis_title="Product Category",
            yaxis_title="Rating"
        )

        st.plotly_chart(fig, use_container_width=True)


st.divider()


# --------------------------------------------------
# CUSTOMER AGE ANALYSIS
# --------------------------------------------------

st.subheader("Customer Age Analysis")

if "customer_age" in filtered_df.columns:

    age_col1, age_col2 = st.columns(2)

    with age_col1:

        fig_age = px.histogram(
            filtered_df,
            x="customer_age",
            nbins=25,
            color_discrete_sequence=["#635BDB"],
            template="plotly_white"
        )

        fig_age.update_layout(
            xaxis_title="Customer Age",
            yaxis_title="Number of Customers"
        )

        st.plotly_chart(
            fig_age,
            use_container_width=True
        )

    with age_col2:

        fig_age_box = px.box(
            filtered_df,
            y="customer_age",
            color_discrete_sequence=["#635BDB"],
            template="plotly_white"
        )

        fig_age_box.update_layout(
            yaxis_title="Customer Age"
        )

        st.plotly_chart(
            fig_age_box,
            use_container_width=True
        )

    age_mean = filtered_df["customer_age"].mean()
    age_median = filtered_df["customer_age"].median()

    metric1, metric2 = st.columns(2)

    metric1.metric(
        "Average Customer Age",
        f"{age_mean:.1f} years"
        if pd.notna(age_mean) else "N/A"
    )

    metric2.metric(
        "Median Customer Age",
        f"{age_median:.1f} years"
        if pd.notna(age_median) else "N/A"
    )


st.divider()


# --------------------------------------------------
# RECOMMENDATION ANALYSIS
# --------------------------------------------------

st.subheader("Recommendation Analysis")

if "recommend_flag" in filtered_df.columns:

    recommendation_data = (
        filtered_df["recommend_flag"]
        .value_counts()
        .rename(index={
            1: "Recommended",
            0: "Not Recommended",
            True: "Recommended",
            False: "Not Recommended"
        })
        .reset_index()
    )

    recommendation_data.columns = [
        "Recommendation",
        "Count"
    ]

    fig_recommendation = px.pie(
        recommendation_data,
        names="Recommendation",
        values="Count",
        hole=0.55,
        color_discrete_sequence=[
            "#635BDB",
            "#D9D6F7"
        ],
        template="plotly_white"
    )

    fig_recommendation.update_traces(
        textinfo="percent+label"
    )

    st.plotly_chart(
        fig_recommendation,
        use_container_width=True
    )


st.divider()


# --------------------------------------------------
# CATEGORY ANALYSIS
# --------------------------------------------------

st.subheader("Product Category Analysis")

if "category" in filtered_df.columns:

    category_data = (
        filtered_df["category"]
        .value_counts()
        .reset_index()
    )

    category_data.columns = ["Category", "Review Count"]

    fig_category = px.bar(
        category_data,
        x="Category",
        y="Review Count",
        color="Category",
        color_discrete_sequence=px.colors.sequential.Purples,
        template="plotly_white",
        text="Review Count"
    )

    fig_category.update_layout(
        showlegend=False,
        xaxis_title="Product Category",
        yaxis_title="Number of Reviews"
    )

    fig_category.update_traces(textposition="outside")

    st.plotly_chart(
        fig_category,
        use_container_width=True
    )


st.divider()


# --------------------------------------------------
# CHANNEL ANALYSIS
# --------------------------------------------------

st.subheader("Review Channel Analysis")

if "channel" in filtered_df.columns:

    channel_data = (
        filtered_df["channel"]
        .value_counts()
        .reset_index()
    )

    channel_data.columns = ["Channel", "Review Count"]

    fig_channel = px.pie(
        channel_data,
        names="Channel",
        values="Review Count",
        hole=0.55,
        template="plotly_white"
    )

    fig_channel.update_traces(
        textinfo="percent+label"
    )

    st.plotly_chart(
        fig_channel,
        use_container_width=True
    )


st.divider()

st.caption(
    "Clothing Intelligence | Exploratory Data Analysis"
)
