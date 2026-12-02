
import streamlit as st

from utils.data_loader import load_data


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("About Clothing Intelligence")

st.caption(
    "An interactive analytics platform for understanding "
    "customer feedback in the women's clothing industry."
)

st.divider()


# --------------------------------------------------
# PROJECT INTRODUCTION
# --------------------------------------------------

st.subheader("Project Introduction")

st.markdown(
    """
    **Clothing Intelligence** is a data analytics and machine
    learning project focused on the Women's Clothing Reviews
    dataset.

    The platform transforms customer review data into useful
    insights through exploratory data analysis, statistical
    analysis, machine learning, natural language processing,
    and topic modeling.

    Its purpose is to understand customer satisfaction,
    product preferences, recommendation behavior, and
    recurring themes in customer feedback.
    """
)


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

st.divider()

st.subheader("Dataset Information")

try:
    df = load_data()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Reviews", f"{len(df):,}")
    col2.metric("Total Features", f"{len(df.columns):,}")

    product_count = (
        df["product_id"].nunique()
        if "product_id" in df.columns else None
    )

    col3.metric(
        "Unique Products",
        f"{product_count:,}"
        if product_count is not None else "N/A"
    )

    st.markdown(
        """
        **Dataset:** Women's Clothing Reviews

        **Data source:** Women's Clothing E-Commerce Reviews dataset.

        **Main information available:**
        - Product identifiers and product categories
        - Customer age and review channel
        - Review titles and review text
        - Customer ratings
        - Recommendation indicators
        """
    )

except Exception as error:
    st.error(f"Unable to load dataset information: {error}")


# --------------------------------------------------
# PROJECT OBJECTIVES
# --------------------------------------------------

st.divider()

st.subheader("Project Objectives")

objectives = [
    "Understand customer review patterns and product preferences.",
    "Analyze ratings and recommendation behavior.",
    "Identify statistical relationships among numerical features.",
    "Build and evaluate machine learning classification models.",
    "Apply advanced NLP preprocessing techniques.",
    "Discover hidden themes using topic modeling.",
    "Present analytical findings through an interactive dashboard."
]

for objective in objectives:
    st.markdown(f"- {objective}")


# --------------------------------------------------
# ANALYTICAL MODULES
# --------------------------------------------------

st.divider()

st.subheader("Analytical Modules")

modules = [
    ("Exploratory Data Analysis", "Explore distributions, categories, and customer behavior."),
    ("Statistical Analysis", "Examine descriptive statistics and feature relationships."),
    ("Machine Learning", "Explore classification models and feature engineering."),
    ("Model Evaluation", "Compare predictive performance using evaluation metrics."),
    ("NLP & Text Analytics", "Analyze and process customer review text."),
    ("Topic Modeling", "Discover recurring themes using LDA.")
]

for title, description in modules:

    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.write(description)


# --------------------------------------------------
# TECHNOLOGY STACK
# --------------------------------------------------

st.divider()

st.subheader("Technology Stack")

technologies = {
    "Programming Language": ["Python"],
    "Data Analysis": ["Pandas", "NumPy"],
    "Visualization": ["Plotly", "Matplotlib", "Seaborn"],
    "Machine Learning": ["Scikit-learn", "XGBoost"],
    "Natural Language Processing": ["NLTK", "spaCy", "Gensim"],
    "Topic Modeling": ["Gensim LDA", "pyLDAvis"],
    "Application Development": ["Streamlit"]
}

for category, tools in technologies.items():

    st.markdown(
        f"**{category}:** {', '.join(tools)}"
    )


# --------------------------------------------------
# PROJECT SCOPE
# --------------------------------------------------

st.divider()

st.subheader("Project Scope")

st.markdown(
    """
    This platform is designed for analytical exploration
    and model evaluation of customer review data.

    The results can help identify patterns in customer
    preferences and feedback. However, observed associations
    do not necessarily establish causal relationships.

    Model evaluation scores reflect the experiments conducted
    on the available dataset and should not be interpreted
    as guaranteed performance on future customer reviews.
    """
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:18px 0;">
        <div style="
            font-size:19px;
            font-weight:700;
            color:#635BDB;
        ">
            Clothing Intelligence
        </div>
        <div style="
            font-size:12px;
            color:#718096;
            margin-top:6px;
        ">
            Women's Clothing Reviews Analytics Platform
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
