
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from utils.data_loader import load_data, get_dataset_summary


# =====================================================
# DESIGN SYSTEM
# =====================================================

COLORS = {
    "primary": "#6558D3",
    "primary_light": "#A69DF0",
    "lavender": "#DCD8FA",
    "teal": "#25A58A",
    "rose": "#E58B9A",
    "navy": "#20243A",
    "muted": "#747B91",
    "grid": "#ECEEF4",
    "background": "#FFFFFF"
}

CHART_FONT = "Inter, Segoe UI, sans-serif"


def style_chart(fig, height=370):

    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(
            family=CHART_FONT,
            size=12,
            color=COLORS["muted"]
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=25, r=25, t=35, b=30),
        hoverlabel=dict(
            bgcolor="#20243A",
            font_color="#FFFFFF",
            bordercolor="#20243A"
        )
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor=COLORS["grid"],
        tickfont=dict(color=COLORS["muted"])
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor=COLORS["grid"],
        zeroline=False,
        tickfont=dict(color=COLORS["muted"])
    )

    return fig



# =====================================================
# PAGE HEADER
# =====================================================

# Add top spacing to prevent the header from being clipped
st.markdown(
    '<div style="height: 24px;"></div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div style="
        color: #6558D3;
        font-size: 11px;
        font-weight: 750;
        letter-spacing: 1.8px;
        text-transform: uppercase;
        margin-bottom: 12px;
        line-height: 1.6;
        padding-top: 4px;
    ">
        BUSINESS INTELLIGENCE / OVERVIEW
    </div>
    """,
    unsafe_allow_html=True
)

st.title("Overview Dashboard")

st.markdown(
    """
    <p style="
        color: #747B91;
        font-size: 14px;
        margin-top: -10px;
    ">
        Understand customer feedback, product preferences,
        ratings and recommendation patterns.
    </p>
    """,
    unsafe_allow_html=True
)

st.write("")


# =====================================================
# LOAD DATA
# =====================================================

try:
    df = load_data()
    summary = get_dataset_summary(df)

except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# =====================================================
# KPI CARDS
# =====================================================

st.markdown(
    """
    <div style="
        font-size: 13px;
        font-weight: 700;
        color: #20243A;
        margin-bottom: 12px;
    ">
        KEY PERFORMANCE INDICATORS
    </div>
    """,
    unsafe_allow_html=True
)

total_products = (
    df["product_id"].nunique()
    if "product_id" in df.columns else None
)

kpi_columns = st.columns(4)

kpis = [
    (
        "TOTAL REVIEWS",
        f"{summary['total_reviews']:,}",
        "Customer feedback records",
        "#6558D3"
    ),
    (
        "AVERAGE RATING",
        f"{summary['average_rating']:.2f} / 5"
        if summary["average_rating"] is not None else "N/A",
        "Average customer rating",
        "#25A58A"
    ),
    (
        "RECOMMENDATION RATE",
        f"{summary['recommendation_rate']:.2f}%"
        if summary["recommendation_rate"] is not None else "N/A",
        "Products recommended",
        "#D28A4D"
    ),
    (
        "TOTAL PRODUCTS",
        f"{total_products:,}"
        if total_products is not None else "N/A",
        "Unique product identifiers",
        "#8C75D9"
    )
]

for column, (label, value, description, accent) in zip(
    kpi_columns, kpis
):

    with column:

        with st.container(border=True):

            st.markdown(
                f"""
                <div style="
                    width: 32px;
                    height: 4px;
                    border-radius: 5px;
                    background: {accent};
                    margin-bottom: 15px;
                "></div>
                <div style="
                    color: #747B91;
                    font-size: 11px;
                    font-weight: 750;
                    letter-spacing: 0.7px;
                ">
                    {label}
                </div>
                <div style="
                    color: #20243A;
                    font-size: 27px;
                    font-weight: 750;
                    margin-top: 7px;
                    margin-bottom: 5px;
                ">
                    {value}
                </div>
                <div style="
                    color: #9298AA;
                    font-size: 11px;
                ">
                    {description}
                </div>
                """,
                unsafe_allow_html=True
            )


st.write("")


# =====================================================
# CUSTOMER RATING DISTRIBUTION
# =====================================================

st.subheader("Customer Rating Distribution")

st.caption(
    "Understand how customers have rated the products."
)

if "rating" in df.columns:

    rating_counts = (
        df["rating"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    rating_counts.columns = ["Rating", "Review Count"]

    rating_colors = [
        "#DCD8FA",
        "#B9B0F2",
        "#9387E7",
        "#7668DB",
        "#5143BB"
    ]

    fig_rating = px.bar(
        rating_counts,
        x="Rating",
        y="Review Count",
        color="Rating",
        color_continuous_scale=[
            [0, "#DCD8FA"],
            [0.5, "#9387E7"],
            [1, "#5143BB"]
        ],
        text="Review Count"
    )

    fig_rating.update_traces(
        textposition="outside",
        marker_line_width=0,
        hovertemplate=(
            "<b>Rating:</b> %{x}"
            "<br><b>Reviews:</b> %{y:,}"
            "<extra></extra>"
        )
    )

    fig_rating.update_layout(
        showlegend=False,
        coloraxis_showscale=False,
        xaxis_title="Customer Rating",
        yaxis_title="Number of Reviews",
        bargap=0.38
    )

    fig_rating = style_chart(fig_rating, 400)

    with st.container(border=True):

        st.plotly_chart(
            fig_rating,
            use_container_width=True,
            config={"displayModeBar": False}
        )

else:
    st.warning("Rating column is unavailable.")


# =====================================================
# RECOMMENDATION AND CATEGORY ANALYSIS
# =====================================================

col1, col2 = st.columns(2)

# -----------------------------------------------------
# RECOMMENDATION DISTRIBUTION
# -----------------------------------------------------

with col1:

    st.subheader("Recommendation Distribution")

    st.caption(
        "How frequently customers recommend products."
    )

    if "recommend_flag" in df.columns:

        recommendation_series = df["recommend_flag"].map(
            {
                1: "Recommended",
                0: "Not Recommended"
            }
        )

        recommendation_counts = (
            recommendation_series
            .value_counts()
            .reindex(
                ["Recommended", "Not Recommended"],
                fill_value=0
            )
            .rename_axis("Recommendation")
            .reset_index(name="Review Count")
        )

        fig_recommendation = px.pie(
            recommendation_counts,
            names="Recommendation",
            values="Review Count",
            hole=0.68,
            color="Recommendation",
            color_discrete_map={
                "Recommended": "#6558D3",
                "Not Recommended": "#DCD8FA"
            }
        )

        fig_recommendation.update_traces(
            textposition="outside",
            textinfo="percent+label",
            marker=dict(
                line=dict(color="#FFFFFF", width=4)
            ),
            hovertemplate=(
                "<b>%{label}</b>"
                "<br>Reviews: %{value:,}"
                "<br>Percentage: %{percent}"
                "<extra></extra>"
            )
        )

        fig_recommendation.update_layout(
            showlegend=False
        )

        fig_recommendation = style_chart(
            fig_recommendation, 350
        )

        with st.container(border=True):

            st.plotly_chart(
                fig_recommendation,
                use_container_width=True,
                config={"displayModeBar": False}
            )

    else:
        st.warning("Recommendation column is unavailable.")


# -----------------------------------------------------
# TOP PRODUCT CATEGORIES
# -----------------------------------------------------

with col2:

    st.subheader("Top Product Categories")

    st.caption(
        "Categories with the highest number of reviews."
    )

    if "category" in df.columns:

        category_counts = (
            df["category"]
            .value_counts()
            .head(10)
            .sort_values()
            .reset_index()
        )

        category_counts.columns = [
            "Category",
            "Review Count"
        ]

        fig_category = px.bar(
            category_counts,
            x="Review Count",
            y="Category",
            orientation="h",
            text="Review Count",
            color_discrete_sequence=[
                COLORS["primary"]
            ]
        )

        fig_category.update_traces(
            textposition="outside",
            marker=dict(
                color=COLORS["primary"],
                line=dict(width=0)
            ),
            hovertemplate=(
                "<b>%{y}</b>"
                "<br>Reviews: %{x:,}"
                "<extra></extra>"
            )
        )

        fig_category.update_layout(
            showlegend=False,
            xaxis_title="Number of Reviews",
            yaxis_title="",
            bargap=0.35
        )

        fig_category = style_chart(
            fig_category, 350
        )

        with st.container(border=True):

            st.plotly_chart(
                fig_category,
                use_container_width=True,
                config={"displayModeBar": False}
            )

    else:
        st.warning("Category column is unavailable.")


# =====================================================
# KEY DATASET INSIGHTS
# =====================================================

st.write("")

st.subheader("Key Dataset Insights")

insight_col1, insight_col2 = st.columns(2)

with insight_col1:

    with st.container(border=True):

        st.markdown("**Customer Feedback**")

        if "rating" in df.columns:

            valid_ratings = df["rating"].dropna()

            if not valid_ratings.empty:

                positive_reviews = (
                    (valid_ratings >= 4).mean() * 100
                )

                st.metric(
                    "Reviews rated 4 or higher",
                    f"{positive_reviews:.2f}%"
                )

                st.write(
                    f"Average rating: "
                    f"**{valid_ratings.mean():.2f} / 5**"
                )

        if "recommend_flag" in df.columns:

            st.write(
                f"Recommendation rate: "
                f"**{summary['recommendation_rate']:.2f}%**"
            )


with insight_col2:

    with st.container(border=True):

        st.markdown("**Dataset Quality**")

        quality_col1, quality_col2 = st.columns(2)

        quality_col1.metric(
            "Missing Values",
            f"{summary['missing_values']:,}"
        )

        quality_col2.metric(
            "Duplicate Rows",
            f"{summary['duplicate_rows']:,}"
        )

        st.write(
            f"Total records: **{len(df):,}**"
        )

        st.write(
            f"Total columns: **{len(df.columns):,}**"
        )


# =====================================================
# FOOTER
# =====================================================

st.write("")

st.divider()

st.markdown(
    """
    <div style="
        text-align: center;
        color: #9298AA;
        font-size: 11px;
        padding: 8px 0;
    ">
        CLOTHING INTELLIGENCE
        &nbsp; | &nbsp;
        WOMEN'S CLOTHING REVIEWS ANALYTICS
    </div>
    """,
    unsafe_allow_html=True
)
