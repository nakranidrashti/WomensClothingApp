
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



# 1. CATEGORY MULTI-SELECT

if "category" in df.columns:

    categories = sorted(
        df["category"].dropna().unique().tolist()
    )

    with filter_col1:
        selected_categories = st.multiselect(
            "Select Product Categories",
            options=categories,
            default=[],
            placeholder="Choose one or more categories",
            key="eda_category_multi",
            on_change=record_filter_interaction
        )

    if selected_categories:
        filtered_df = filtered_df[
            filtered_df["category"].isin(selected_categories)
        ]


# 2. CHANNEL MULTI-SELECT

if "channel" in df.columns:

    channels = sorted(
        df["channel"].dropna().unique().tolist()
    )

    with filter_col2:
        selected_channels = st.multiselect(
            "Select Review Channels",
            options=channels,
            default=[],
            placeholder="Choose one or more channels",
            key="eda_channel_multi",
            on_change=record_filter_interaction
        )

    if selected_channels:
        filtered_df = filtered_df[
            filtered_df["channel"].isin(selected_channels)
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



# 5. REVIEW SEARCH

search_columns = [
    col for col in ["review_title", "review_text"]
    if col in df.columns
]

if search_columns:

    search_query = st.text_input(
        "Search Reviews by Keyword",
        placeholder="Example: comfortable, dress, quality...",
        key="eda_review_search",
        on_change=record_filter_interaction
    )

    if search_query.strip():

        search_mask = pd.Series(
            False,
            index=filtered_df.index
        )

        for col in search_columns:
            search_mask |= (
                filtered_df[col]
                .fillna("")
                .astype(str)
                .str.contains(
                    search_query.strip(),
                    case=False,
                    regex=False
                )
            )

        filtered_df = filtered_df[search_mask]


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



# --------------------------------------------------
# CUSTOM INTERACTIVE CHART BUILDER
# --------------------------------------------------

st.divider()

st.subheader("Custom Interactive Chart Builder")

st.caption(
    "Create and customize visualizations using the filtered dataset."
)

# Identify suitable columns dynamically
numeric_cols = filtered_df.select_dtypes(
    include="number"
).columns.tolist()

excluded_cols = [
    "review_text",
    "review_title",
    "product_id",
    "model_text"
]

categorical_cols = [
    col for col in filtered_df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns
    if col not in excluded_cols
    and filtered_df[col].nunique(dropna=True) <= 30
]

chart_type = st.selectbox(
    "Choose Chart Type",
    ["Bar Chart", "Histogram", "Box Plot", "Scatter Plot", "Pie Chart"],
    key="custom_chart_type"
)

fig = None

# BAR CHART
if chart_type == "Bar Chart":

    if categorical_cols:

        x_col = st.selectbox(
            "Select Category",
            categorical_cols,
            key="bar_x"
        )

        color_col = st.selectbox(
            "Group By (Color)",
            ["None"] + categorical_cols,
            key="bar_color"
        )

        fig = px.histogram(
            filtered_df,
            x=x_col,
            color=None if color_col == "None" else color_col,
            barmode="group",
            template="plotly_white",
            title=f"Count Distribution of {x_col}"
        )

    else:
        st.warning("No suitable categorical columns available.")

# HISTOGRAM
elif chart_type == "Histogram":

    if numeric_cols:

        x_col = st.selectbox(
            "Select Numerical Column",
            numeric_cols,
            key="hist_x"
        )

        bins = st.slider(
            "Number of Bins",
            min_value=5,
            max_value=100,
            value=25,
            key="hist_bins"
        )

        fig = px.histogram(
            filtered_df,
            x=x_col,
            nbins=bins,
            template="plotly_white",
            title=f"Distribution of {x_col}"
        )

    else:
        st.warning("No numerical columns available.")

# BOX PLOT
elif chart_type == "Box Plot":

    if categorical_cols and numeric_cols:

        x_col = st.selectbox(
            "Select Category",
            categorical_cols,
            key="box_x"
        )

        y_col = st.selectbox(
            "Select Numerical Column",
            numeric_cols,
            key="box_y"
        )

        fig = px.box(
            filtered_df,
            x=x_col,
            y=y_col,
            color=x_col,
            template="plotly_white",
            title=f"{y_col} Distribution by {x_col}"
        )

    else:
        st.warning("Suitable categorical and numerical columns are required.")

# SCATTER PLOT
elif chart_type == "Scatter Plot":

    if len(numeric_cols) >= 2:

        x_col = st.selectbox(
            "Select X Axis",
            numeric_cols,
            key="scatter_x"
        )

        y_options = [
            col for col in numeric_cols if col != x_col
        ]

        y_col = st.selectbox(
            "Select Y Axis",
            y_options,
            key="scatter_y"
        )

        fig = px.scatter(
            filtered_df,
            x=x_col,
            y=y_col,
            template="plotly_white",
            title=f"{y_col} vs {x_col}"
        )

    else:
        st.warning("At least two numerical columns are required.")

# PIE CHART
elif chart_type == "Pie Chart":

    if categorical_cols:

        names_col = st.selectbox(
            "Select Category",
            categorical_cols,
            key="pie_names"
        )

        pie_data = (
            filtered_df[names_col]
            .value_counts()
            .reset_index()
        )

        pie_data.columns = ["Category", "Count"]

        fig = px.pie(
            pie_data,
            names="Category",
            values="Count",
            hole=0.4,
            template="plotly_white",
            title=f"Distribution of {names_col}"
        )

    else:
        st.warning("No suitable categorical columns available.")

# DISPLAY CHART
if fig is not None:

    fig.update_layout(
        height=500,
        hovermode="closest"
    )

    fig.update_traces(
        hovertemplate=None,
        hoverlabel=dict(
            bgcolor="white",
            font_size=13
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": True,
            "scrollZoom": True
        }
    )


st.divider()

st.caption(
    "Clothing Intelligence | Exploratory Data Analysis"
)
