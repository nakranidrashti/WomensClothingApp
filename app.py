
import streamlit as st

from utils.theme import load_css, APP_NAME


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_css()


# =====================================================
# PAGE DEFINITIONS
# =====================================================

dashboard = st.Page(
    "pages/overview_dashboard.py",
    title="Overview Dashboard",
    icon=":material/dashboard:",
    default=True
)

dataset = st.Page(
    "pages/dataset_overview.py",
    title="Dataset Overview",
    icon=":material/database:"
)

eda = st.Page(
    "pages/eda.py",
    title="Exploratory Data Analysis",
    icon=":material/query_stats:"
)

statistics = st.Page(
    "pages/statistical_analyis.py",
    title="Statistical Analysis",
    icon=":material/analytics:"
)

ml = st.Page(
    "pages/ml.py",
    title="Machine Learning",
    icon=":material/model_training:"
)

csv_prediction = st.Page(
    "pages/csv_batch_prediction.py",
    title="CSV Batch Prediction",
    icon=":material/upload_file:"
)

evaluation = st.Page(
    "pages/model_evaluation.py",
    title="Model Evaluation",
    icon=":material/assessment:"
)

sentiment = st.Page(
    "pages/review_sentiment_analysis.py",
    title="Review Sentiment Analysis",
    icon=":material/psychology:"
)

nlp = st.Page(
    "pages/nlp_text_analytics.py",
    title="NLP & Text Analytics",
    icon=":material/text_fields:"
)

topics = st.Page(
    "pages/topic_modeling.py",
    title="Topic Modeling",
    icon=":material/topic:"
)

about = st.Page(
    "pages/about.py",
    title="About Project",
    icon=":material/info:"
)


# =====================================================
# CENTRAL NAVIGATION
# =====================================================

pages = {
    "Dashboard": [
        dashboard,
        dataset
    ],

    "Analytics": [
        eda,
        statistics
    ],

    "Machine Learning": [
    ml,
    csv_prediction,
    evaluation,
    sentiment
    ],

    "Text Intelligence": [
        nlp,
        topics
    ],

    "Information": [
        about
    ]
}

navigation = st.navigation(
    pages,
    position="hidden"
)


# =====================================================
# CUSTOM SIDEBAR
# =====================================================

with st.sidebar:

    # BRANDING

    st.html("""
        <div class="sidebar-brand">

            <div class="brand-icon">
                CI
            </div>

            <div class="brand-name">
                Clothing Intelligence
            </div>

            <div class="brand-caption">
                FASHION REVIEWS ANALYTICS PLATFORM
            </div>

        </div>
    """)

    st.divider()


    # DASHBOARD

    st.markdown(
        '<div class="sidebar-section">DASHBOARD</div>',
        unsafe_allow_html=True
    )

    st.page_link(
        dashboard,
        label="Overview Dashboard",
        icon=":material/dashboard:"
    )

    st.page_link(
        dataset,
        label="Dataset Overview",
        icon=":material/database:"
    )


    # ANALYTICS

    st.markdown(
        '<div class="sidebar-section">ANALYTICS</div>',
        unsafe_allow_html=True
    )

    st.page_link(
        eda,
        label="Exploratory Data Analysis",
        icon=":material/query_stats:"
    )

    st.page_link(
        statistics,
        label="Statistical Analysis",
        icon=":material/analytics:"
    )


    # MACHINE LEARNING

    st.markdown(
        '<div class="sidebar-section">MACHINE LEARNING</div>',
        unsafe_allow_html=True
    )

    st.page_link(
        ml,
        label="Machine Learning",
        icon=":material/model_training:"
    )

    st.page_link(
        csv_prediction,
        label="CSV Batch Prediction",
        icon=":material/upload_file:"
    )

    st.page_link(
        evaluation,
        label="Model Evaluation",
        icon=":material/assessment:"
    )

    st.page_link(
        sentiment,
        label="Review Sentiment Analysis",
        icon=":material/psychology:"
    )


    # TEXT INTELLIGENCE

    st.markdown(
        '<div class="sidebar-section">TEXT INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.page_link(
        nlp,
        label="NLP & Text Analytics",
        icon=":material/text_fields:"
    )

    st.page_link(
        topics,
        label="Topic Modeling",
        icon=":material/topic:"
    )


    # INFORMATION

    st.markdown(
        '<div class="sidebar-section">INFORMATION</div>',
        unsafe_allow_html=True
    )

    st.page_link(
        about,
        label="About Project",
        icon=":material/info:"
    )


# =====================================================
# RUN SELECTED PAGE
# =====================================================

navigation.run()
