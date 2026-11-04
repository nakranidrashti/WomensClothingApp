
import streamlit as st
import pandas as pd
import plotly.express as px

from collections import Counter
import re

from utils.data_loader import load_data


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("NLP & Text Analytics")
st.caption(
    "Explore customer review text, preprocessing, "
    "word frequency, and language patterns."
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
# SELECT TEXT COLUMN
# --------------------------------------------------

st.subheader("Review Text Dataset")

preferred_columns = [
    "text_domain_cleaned",
    "text_ner_filtered",
    "review_text"
]

available_text_columns = [
    column
    for column in preferred_columns
    if column in df.columns
]

if not available_text_columns:
    st.error("No supported review text columns were found.")
    st.stop()

default_column = (
    "text_domain_cleaned"
    if "text_domain_cleaned" in available_text_columns
    else available_text_columns[0]
)

selected_text_column = st.selectbox(
    "Select Text Representation",
    options=available_text_columns,
    index=available_text_columns.index(default_column)
)

text_data = (
    df[selected_text_column]
    .dropna()
    .astype(str)
)

valid_text = text_data[
    text_data.str.strip().ne("")
]

st.info(
    f"Using **{selected_text_column}** — "
    f"{len(valid_text):,} non-empty reviews."
)


st.divider()


# --------------------------------------------------
# TEXT SUMMARY
# --------------------------------------------------

st.subheader("Text Summary")

word_counts = valid_text.apply(
    lambda text: len(text.split())
)

character_counts = valid_text.str.len()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Non-empty Reviews",
    f"{len(valid_text):,}"
)

col2.metric(
    "Total Words",
    f"{word_counts.sum():,}"
)

col3.metric(
    "Average Words per Review",
    f"{word_counts.mean():.1f}"
    if not word_counts.empty else "N/A"
)

col4.metric(
    "Average Characters",
    f"{character_counts.mean():.1f}"
    if not character_counts.empty else "N/A"
)


st.divider()


# --------------------------------------------------
# REVIEW LENGTH DISTRIBUTION
# --------------------------------------------------

st.subheader("Review Length Distribution")

length_data = pd.DataFrame({
    "Word Count": word_counts
})

fig_length = px.histogram(
    length_data,
    x="Word Count",
    nbins=40,
    color_discrete_sequence=["#635BDB"],
    template="plotly_white"
)

fig_length.update_layout(
    xaxis_title="Words per Review",
    yaxis_title="Number of Reviews"
)

st.plotly_chart(
    fig_length,
    use_container_width=True
)


st.divider()


# --------------------------------------------------
# WORD FREQUENCY
# --------------------------------------------------

st.subheader("Most Frequently Used Words")

@st.cache_data(show_spinner="Calculating word frequencies...")
def calculate_word_frequency(texts, top_n=20):

    counter = Counter()

    for text in texts:

        words = re.findall(
            r"\b[a-zA-Z]{2,}\b",
            text.lower()
        )

        counter.update(words)

    return pd.DataFrame(
        counter.most_common(top_n),
        columns=["Word", "Frequency"]
    )


top_n = st.slider(
    "Number of words to display",
    min_value=10,
    max_value=50,
    value=20,
    step=5
)

frequency_df = calculate_word_frequency(
    valid_text.tolist(),
    top_n
)

if not frequency_df.empty:

    fig_words = px.bar(
        frequency_df.sort_values("Frequency"),
        x="Frequency",
        y="Word",
        orientation="h",
        text="Frequency",
        color="Frequency",
        color_continuous_scale="Purples",
        template="plotly_white"
    )

    fig_words.update_layout(
        yaxis_title="",
        xaxis_title="Word Frequency",
        coloraxis_showscale=False
    )

    fig_words.update_traces(
        textposition="outside"
    )

    st.plotly_chart(
        fig_words,
        use_container_width=True
    )


st.divider()


# --------------------------------------------------
# REVIEW TEXT EXPLORER
# --------------------------------------------------

st.subheader("Review Text Explorer")

search_term = st.text_input(
    "Search within customer reviews",
    placeholder="Enter a word or phrase..."
)

if search_term.strip():

    matching_reviews = df[
        df[selected_text_column]
        .fillna("")
        .astype(str)
        .str.contains(
            search_term,
            case=False,
            regex=False
        )
    ]

    st.write(
        f"Matching reviews: **{len(matching_reviews):,}**"
    )

    display_columns = [
        column
        for column in [
            "product_id",
            "rating",
            "recommend_flag",
            "review_text",
            selected_text_column
        ]
        if column in matching_reviews.columns
    ]

    st.dataframe(
        matching_reviews[display_columns].head(100),
        use_container_width=True,
        hide_index=True
    )

else:
    st.caption(
        "Enter a word or phrase to explore matching customer reviews."
    )


st.divider()


# --------------------------------------------------
# TEXT ANALYSIS BY RATING
# --------------------------------------------------

st.subheader("Review Text by Rating")

if "rating" in df.columns:

    rating_text = df[
        [selected_text_column, "rating"]
    ].dropna().copy()

    rating_summary = (
        rating_text
        .groupby("rating")
        .agg(
            Review_Count=(selected_text_column, "count"),
            Average_Word_Count=(
                selected_text_column,
                lambda values: values.astype(str)
                .str.split()
                .str.len()
                .mean()
            )
        )
        .reset_index()
    )

    fig_rating_text = px.bar(
        rating_summary,
        x="rating",
        y="Average_Word_Count",
        color="rating",
        text="Average_Word_Count",
        color_continuous_scale="Purples",
        template="plotly_white"
    )

    fig_rating_text.update_layout(
        showlegend=False,
        coloraxis_showscale=False,
        xaxis_title="Customer Rating",
        yaxis_title="Average Words per Review"
    )

    fig_rating_text.update_traces(
        texttemplate="%{y:.1f}",
        textposition="outside"
    )

    st.plotly_chart(
        fig_rating_text,
        use_container_width=True
    )

    st.dataframe(
        rating_summary.round(2),
        use_container_width=True,
        hide_index=True
    )


st.divider()


# --------------------------------------------------
# PREPROCESSING INFORMATION
# --------------------------------------------------

st.subheader("Text Preprocessing Techniques")

preprocessing_steps = [
    "Text normalization and cleaning",
    "Tokenization",
    "Stopword removal",
    "Stemming and lemmatization",
    "Named Entity Recognition (NER) filtering",
    "Part-of-Speech (POS) tagging",
    "Domain-specific text cleaning"
]

for step in preprocessing_steps:
    st.markdown(f"- {step}")


st.caption(
    "Word frequency represents token occurrence, not sentiment. "
    "Sentiment conclusions require a separately validated "
    "sentiment analysis method."
)

st.divider()

st.caption(
    "Clothing Intelligence | NLP & Text Analytics"
)
