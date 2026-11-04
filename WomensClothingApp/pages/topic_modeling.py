
import streamlit as st
import pandas as pd
import plotly.express as px
import streamlit.components.v1 as components

from pathlib import Path

from utils.data_loader import load_data


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("Topic Modeling")
st.caption(
    "Discover hidden themes and recurring patterns "
    "in customer reviews using Latent Dirichlet Allocation."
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
# DATASET INFORMATION
# --------------------------------------------------

st.subheader("Topic Modeling Dataset")

text_column = (
    "text_domain_cleaned"
    if "text_domain_cleaned" in df.columns
    else "review_text"
)

valid_reviews = (
    df[text_column]
    .dropna()
    .astype(str)
    .str.strip()
)

valid_reviews = valid_reviews[valid_reviews.ne("")]

col1, col2, col3 = st.columns(3)

col1.metric("Total Dataset Records", f"{len(df):,}")
col2.metric("Available Text Reviews", f"{len(valid_reviews):,}")
col3.metric("Text Feature", text_column)


st.divider()


# --------------------------------------------------
# LDA METHODOLOGY
# --------------------------------------------------

st.subheader("Latent Dirichlet Allocation (LDA)")

st.markdown(
    """
    Latent Dirichlet Allocation (LDA) is an unsupervised
    topic modeling algorithm. It identifies groups of words
    that frequently occur together and represents documents
    as mixtures of topics.

    **Methodology used in this project:**

    1. Prepare and clean customer review text.
    2. Use TF-IDF filtering to help select the vocabulary.
    3. Create a Bag-of-Words representation for LDA.
    4. Train LDA models with different topic counts.
    5. Evaluate topic coherence.
    6. Select the topic count with the highest coherence
       among the tested configurations.
    """
)


st.divider()


# --------------------------------------------------
# TOPIC COUNT EXPERIMENT
# --------------------------------------------------

st.subheader("Topic Count Optimization")

coherence_data = pd.DataFrame({
    "Number of Topics": [
        2, 3, 4, 5, 6, 7, 8, 9, 10
    ],
    "Coherence Score": [
        0.3553,
        0.4359,
        0.4192,
        0.4471,
        0.4383,
        0.4383,
        0.45326814953551564,
        0.4275,
        0.4509
    ]
})

best_result = coherence_data.loc[
    coherence_data["Coherence Score"].idxmax()
]

col1, col2 = st.columns(2)

col1.metric(
    "Optimal Number of Topics",
    int(best_result["Number of Topics"])
)

col2.metric(
    "Best Coherence Score",
    f"{best_result['Coherence Score']:.4f}"
)


fig_coherence = px.line(
    coherence_data,
    x="Number of Topics",
    y="Coherence Score",
    markers=True,
    text="Coherence Score",
    template="plotly_white"
)

fig_coherence.update_traces(
    line=dict(color="#635BDB", width=3),
    marker=dict(size=9),
    texttemplate="%{y:.4f}",
    textposition="top center"
)

fig_coherence.update_layout(
    xaxis_title="Number of Topics",
    yaxis_title="C_v Coherence Score",
    xaxis=dict(
        tickmode="linear",
        dtick=1
    )
)

st.plotly_chart(
    fig_coherence,
    use_container_width=True
)


st.dataframe(
    coherence_data.round(4),
    use_container_width=True,
    hide_index=True
)


st.info(
    "The 8-topic model achieved the highest C_v coherence "
    "score (0.4533) among the nine tested topic configurations. "
    "This identifies the best result within the tested range, "
    "not necessarily a globally optimal topic count."
)


st.divider()


# --------------------------------------------------
# TOPIC INTERPRETATION
# --------------------------------------------------

st.subheader("Identified Topic Themes")

topic_themes = pd.DataFrame({
    "Topic": [
        "Topic 1",
        "Topic 2",
        "Topic 3",
        "Topic 4",
        "Topic 5",
        "Topic 6",
        "Topic 7",
        "Topic 8"
    ],
    "Interpreted Theme": [
        "Body measurements and garment fit",
        "Sizing and fit preferences",
        "Shirts, colours and fabric",
        "Waist, dresses and garment length",
        "Pants, jeans and stretch",
        "Purchase experience and product value",
        "Dress appearance and fabric quality",
        "Comfort, softness and overall satisfaction"
    ]
})

st.dataframe(
    topic_themes,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "These are human interpretations of the dominant word "
    "patterns in the eight-topic LDA model."
)


st.divider()


# --------------------------------------------------
# PYLDAVIS VISUALIZATION
# --------------------------------------------------

st.subheader("Interactive LDA Visualization")

BASE_DIR = Path(__file__).resolve().parent.parent

possible_directories = [
    BASE_DIR / "saved_data",
    BASE_DIR / "artifacts",
    BASE_DIR
]

html_files = []

for directory in possible_directories:

    if directory.exists():

        html_files.extend(
            file_path
            for file_path in directory.glob("*.html")
            if file_path.is_file()
        )

# Remove duplicate paths while preserving order.
html_files = list(dict.fromkeys(html_files))

if html_files:

    selected_html = st.selectbox(
        "Select a saved pyLDAvis HTML file",
        options=html_files,
        format_func=lambda path: path.name
    )

    try:

        html_content = selected_html.read_text(
            encoding="utf-8"
        )

        components.html(
            html_content,
            height=750,
            scrolling=True
        )

    except Exception as error:
        st.error(
            f"Unable to display the HTML visualization: {error}"
        )

else:

    st.warning(
        "No saved HTML visualization was found in the project's "
        "root, saved_data, or artifacts folders."
    )

    st.caption(
        "Place your generated pyLDAvis HTML file in saved_data "
        "to display it here."
    )


st.divider()


# --------------------------------------------------
# TOPIC MODELING CONCLUSION
# --------------------------------------------------

st.subheader("Topic Modeling Conclusion")

st.markdown(
    """
    The LDA experiment identified eight interpretable themes
    within customer reviews.

    The topics primarily reflect garment fit, sizing,
    fabric characteristics, clothing types, purchase experience,
    comfort, and customer satisfaction.

    The selected model achieved a C_v coherence score of 0.4533.
    These results provide an unsupervised view of recurring
    customer concerns and preferences.
    """
)


st.caption(
    "Clothing Intelligence | Topic Modeling"
)
