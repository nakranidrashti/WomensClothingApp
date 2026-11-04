
import streamlit as st
import pandas as pd

from utils.data_loader import load_data, get_dataset_summary


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("Dataset Overview")
st.caption(
    "Explore the structure, quality, and contents "
    "of the Women's Clothing Reviews dataset."
)

st.divider()


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

try:
    df = load_data()
    summary = get_dataset_summary(df)

except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# --------------------------------------------------
# DATASET SUMMARY
# --------------------------------------------------

st.subheader("Dataset Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Total Features", f"{len(df.columns):,}")
col3.metric("Missing Values", f"{summary['missing_values']:,}")
col4.metric("Duplicate Rows", f"{summary['duplicate_rows']:,}")


st.divider()


# --------------------------------------------------
# DATASET DIMENSIONS
# --------------------------------------------------

st.subheader("Dataset Dimensions")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Rows**")
    st.title(f"{df.shape[0]:,}")

with col2:
    st.markdown("**Columns**")
    st.title(f"{df.shape[1]:,}")


st.divider()


# --------------------------------------------------
# COLUMN INFORMATION
# --------------------------------------------------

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
    use_container_width=True,
    hide_index=True
)


st.divider()


# --------------------------------------------------
# DATA PREVIEW
# --------------------------------------------------

st.subheader("Dataset Preview")

preview_rows = st.slider(
    "Number of rows to display",
    min_value=5,
    max_value=50,
    value=10,
    step=5
)

st.dataframe(
    df.head(preview_rows),
    use_container_width=True,
    hide_index=True
)


st.divider()


# --------------------------------------------------
# DATA TYPES DISTRIBUTION
# --------------------------------------------------

st.subheader("Data Type Distribution")

dtype_counts = (
    df.dtypes.astype(str)
    .value_counts()
    .reset_index()
)

dtype_counts.columns = ["Data Type", "Column Count"]

st.bar_chart(
    dtype_counts.set_index("Data Type"),
    use_container_width=True
)


st.divider()


# --------------------------------------------------
# DATA QUALITY
# --------------------------------------------------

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
    "Clothing Intelligence | Dataset Overview"
)
