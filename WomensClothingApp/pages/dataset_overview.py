
import streamlit as st
import pandas as pd
import numpy as np

from io import BytesIO
from pandas.api.types import (
    is_numeric_dtype,
    is_datetime64_any_dtype
)

from utils.data_loader import load_data, get_dataset_summary


# ==================================================
# CACHED CSV UPLOAD LOADER
# ==================================================

@st.cache_data(show_spinner="Processing uploaded dataset...")
def load_uploaded_csv(file_bytes):
    """Load and cache an uploaded CSV file."""
    return pd.read_csv(BytesIO(file_bytes))


# ==================================================
# PAGE HEADER
# ==================================================

st.title("Dataset Overview")

st.caption(
    "Explore, upload, search, filter, and sort "
    "your Women's Clothing Reviews dataset."
)

st.divider()


# ==================================================
# DATASET SOURCE
# ==================================================

st.subheader("Dataset Source")

uploaded_file = st.file_uploader(
    "Upload your own CSV dataset",
    type=["csv"],
    help="Upload a CSV file to explore your own dataset."
)

try:
    if uploaded_file is not None:

        df = load_uploaded_csv(uploaded_file.getvalue())

        if df.empty:
            st.error("The uploaded dataset is empty.")
            st.stop()

        st.success(
            f"Uploaded successfully: {uploaded_file.name}"
        )

    else:
        df = load_data()

        st.info(
            "Using the default Women's Clothing Reviews dataset."
        )

except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# ==================================================
# DATASET SUMMARY
# ==================================================

summary = get_dataset_summary(df)

st.subheader("Dataset Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Total Features", f"{len(df.columns):,}")
col3.metric("Missing Values", f"{summary['missing_values']:,}")
col4.metric("Duplicate Rows", f"{summary['duplicate_rows']:,}")

st.divider()


# ==================================================
# DATASET DIMENSIONS
# ==================================================

st.subheader("Dataset Dimensions")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Rows**")
    st.title(f"{df.shape[0]:,}")

with col2:
    st.markdown("**Columns**")
    st.title(f"{df.shape[1]:,}")

st.divider()


# ==================================================
# COLUMN INFORMATION
# ==================================================

st.subheader("Column Information")

column_info = pd.DataFrame({
    "Column Name": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Non-Null Count": df.notna().sum().values,
    "Missing Count": df.isna().sum().values,
    "Missing Percentage": (
        df.isna().mean().values * 100
    ).round(2)
})

st.dataframe(
    column_info,
    width="stretch",
    hide_index=True
)

st.divider()


# ==================================================
# INTERACTIVE DATA EXPLORER
# ==================================================

st.subheader("Interactive Data Explorer")

st.caption(
    "Search records, apply multiple filters, "
    "and sort the results dynamically."
)

# --------------------------------------------------
# SEARCH
# --------------------------------------------------

search_query = st.text_input(
    "Search across all columns",
    placeholder="Enter a keyword to search...",
    key="dataset_search"
)

filtered_df = df.copy()

if search_query.strip():

    search_mask = (
        filtered_df.astype("string")
        .apply(
            lambda column: column.str.contains(
                search_query.strip(),
                case=False,
                na=False,
                regex=False
            )
        )
        .any(axis=1)
    )

    filtered_df = filtered_df[search_mask]


# --------------------------------------------------
# FILTER COLUMN SELECTION
# --------------------------------------------------

filter_candidates = []

for column in df.columns:

    series = df[column]

    if is_datetime64_any_dtype(series):
        continue

    if is_numeric_dtype(series):
        filter_candidates.append(column)

    elif series.nunique(dropna=True) <= 50:
        filter_candidates.append(column)


selected_filters = st.multiselect(
    "Select columns to filter",
    options=filter_candidates,
    placeholder="Choose one or more columns..."
)


# --------------------------------------------------
# DYNAMIC FILTERS
# --------------------------------------------------

if selected_filters:

    st.markdown("**Apply Filters**")

    filter_columns = st.columns(2)

    for index, column in enumerate(selected_filters):

        series = df[column]

        with filter_columns[index % 2]:

            st.markdown(f"**{column}**")

            # Numeric filter

            if is_numeric_dtype(series):

                numeric_values = pd.to_numeric(
                    series,
                    errors="coerce"
                ).dropna()

                if numeric_values.empty:
                    st.caption("No numeric values available.")
                    continue

                min_value = float(numeric_values.min())
                max_value = float(numeric_values.max())

                if min_value == max_value:
                    st.caption(
                        f"All available values: {min_value:g}"
                    )
                    continue

                if (
                    pd.api.types.is_integer_dtype(series)
                    and min_value.is_integer()
                    and max_value.is_integer()
                ):

                    selected_range = st.slider(
                        f"Select {column} range",
                        min_value=int(min_value),
                        max_value=int(max_value),
                        value=(int(min_value), int(max_value)),
                        key=f"numeric_filter_{column}"
                    )

                else:

                    selected_range = st.slider(
                        f"Select {column} range",
                        min_value=min_value,
                        max_value=max_value,
                        value=(min_value, max_value),
                        key=f"numeric_filter_{column}"
                    )

                filtered_df = filtered_df[
                    pd.to_numeric(
                        filtered_df[column],
                        errors="coerce"
                    ).between(
                        selected_range[0],
                        selected_range[1]
                    )
                ]

            # Categorical filter

            else:

                available_values = (
                    series.dropna()
                    .unique()
                    .tolist()
                )

                selected_values = st.multiselect(
                    f"Select {column} values",
                    options=available_values,
                    default=[],
                    key=f"category_filter_{column}"
                )

                if selected_values:

                    filtered_df = filtered_df[
                        filtered_df[column].isin(selected_values)
                    ]


# --------------------------------------------------
# SORTING
# --------------------------------------------------

st.divider()

st.markdown("**Sort Dataset**")

sort_col1, sort_col2 = st.columns(2)

with sort_col1:

    sort_column = st.selectbox(
        "Sort by column",
        options=["None"] + df.columns.tolist()
    )

with sort_col2:

    sort_order = st.selectbox(
        "Sort order",
        options=["Ascending", "Descending"]
    )

if sort_column != "None":

    filtered_df = filtered_df.sort_values(
        by=sort_column,
        ascending=(sort_order == "Ascending"),
        na_position="last"
    )


# --------------------------------------------------
# FILTER RESULTS
# --------------------------------------------------

st.divider()

result_col1, result_col2 = st.columns(2)

result_col1.metric(
    "Filtered Records",
    f"{len(filtered_df):,}"
)

result_col2.metric(
    "Records Remaining",
    f"{(len(filtered_df) / len(df) * 100):.2f}%"
)

st.dataframe(
    filtered_df,
    width="stretch",
    hide_index=True
)


# --------------------------------------------------
# DOWNLOAD FILTERED DATA
# --------------------------------------------------

csv_data = filtered_df.to_csv(index=False).encode("utf-8")
Intelligence
st.download_button(
    label="Download Filtered Dataset",
    data=csv_data,
    file_name="filtered_dataset.csv",
    mime="text/csv"
)


# ==================================================
# DATA PREVIEW
# ==================================================

st.divider()

st.subheader("Dataset Preview")

preview_rows = st.slider(
    "Number of original dataset rows to display",
    min_value=5,
    max_value=50,
    value=10,
    step=5
)

st.dataframe(
    df.head(preview_rows),
    width="stretch",
    hide_index=True
)


# ==================================================
# DATA TYPE DISTRIBUTION
# ==================================================

st.divider()

st.subheader("Data Type Distribution")

dtype_counts = (
    df.dtypes.astype(str)
    .value_counts()
    .reset_index()
)

dtype_counts.columns = ["Data Type", "Column Count"]

st.bar_chart(
    dtype_counts.set_index("Data Type"),
    width="stretch"
)


# ==================================================
# DATA QUALITY
# ==================================================

st.divider()

st.subheader("Data Quality Assessment")

quality_col1, quality_col2 = st.columns(2)

with quality_col1:

    st.markdown("**Missing Values**")

    if summary["missing_values"] == 0:
        st.success("No missing values found.")
    else:
        st.warning(
            f"{summary['missing_values']:,} missing values found."
        )

with quality_col2:

    st.markdown("**Duplicate Records**")

    if summary["duplicate_rows"] == 0:
        st.success("No duplicate rows found.")
    else:
        st.warning(
            f"{summary['duplicate_rows']:,} duplicate rows found."
        )


st.divider()

st.caption(
    "Clothing Intelligence | Interactive Dataset Explorer"
)
