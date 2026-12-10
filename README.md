# Women’s Clothing Intelligence & Recommendation System

An end-to-end Data Science and Machine Learning project that analyzes women's clothing products, customer reviews, and shopping behavior to generate data-driven insights and product recommendations.

## Project Overview

The Women’s Clothing Intelligence & Recommendation System is designed to understand customer preferences, analyze product reviews, predict purchase recommendations, and extract meaningful insights from customer feedback.

The project combines Exploratory Data Analysis (EDA), Natural Language Processing (NLP), Sentiment Analysis, Machine Learning, and an interactive Streamlit dashboard.

## Key Features

- **Interactive Dashboard:** Explore important business metrics and customer insights.
- **Exploratory Data Analysis:** Analyze customer demographics, product categories, ratings, and shopping patterns.
- **Sentiment Analysis:** Identify positive, negative, and neutral customer opinions using VADER and DistilBERT.
- **Machine Learning:** Predict whether a customer would recommend a product.
- **Model Evaluation:** Compare multiple ML models using performance metrics.
- **Batch Prediction:** Upload CSV files to generate predictions for multiple records.
- **Review Analysis:** Analyze customer feedback and sentiment.
- **Topic Modeling:** Discover common themes and topics in customer reviews.
- **Statistical Analysis:** Explore statistical relationships and patterns in the dataset.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| NLP | NLTK, VADER |
| Deep Learning | DistilBERT, Transformers |
| Model Evaluation | Accuracy, Precision, Recall, F1-score, ROC-AUC |
| Web Application | Streamlit |

## Dataset Information

The project uses a Women's Clothing Reviews dataset.

**Dataset Summary:**
- Total Records: 23,483
- Total Features: 49
- Missing Values: 0 (after preprocessing)
- Duplicate Records: 0 (after preprocessing)

The dataset includes customer information, product categories, ratings, review text, and recommendation labels.

## Machine Learning Models

The following models were developed and evaluated:

- Logistic Regression
- Random Forest
- XGBoost
- Bayesian Optimization-based XGBoost

### Model Performance

| Model | F1-Score | ROC-AUC |
|---|---:|---:|
| Bayesian XGBoost | 0.9661 | 0.9806 |
| Baseline XGBoost | 0.9658 | — |
| GridSearch Logistic Regression | 0.9618 | — |
| Random Forest | 0.9620 | — |

**Best Performing Model:** Bayesian Optimization-based XGBoost with an F1-score of 0.9661 and ROC-AUC of 0.9806.

## Sentiment Analysis

Two approaches were implemented:

**1. VADER**
- Lexicon-based sentiment analysis.
- Classifies reviews as Positive, Negative, or Neutral.

**2. DistilBERT**
- Transformer-based sentiment analysis.
- Understands contextual meaning in customer reviews.
- Achieved 85.87% test accuracy.

## Application Pages

The Streamlit application includes:

1. Overview Dashboard
2. Dataset Overview
3. Exploratory Data Analysis
4. Machine Learning
5. CSV Batch Prediction
6. Model Evaluation
7. Review Sentiment Analysis
8. NLP Text Analytics
9. Topic Modeling
10. Statistical Analysis
11. About

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/nakranidrashti/WomensClothingApp.git
```

### 2. Navigate to the Project Folder

```bash
cd WomensClothingApp
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

Note: Run the command using the actual Streamlit entry-point filename in the project.

## Project Objectives

- Understand customer purchasing behavior.
- Identify customer satisfaction patterns.
- Analyze product reviews using NLP.
- Predict customer product recommendations.
- Compare machine learning model performance.
- Provide meaningful insights through an interactive dashboard.

## Future Enhancements

- Personalized recommendation algorithms.
- Advanced deep learning models.
- Real-time recommendation capabilities.
- Product similarity-based recommendations.
- Improved model explainability using SHAP.

## Author

**Drashti Nakrani**

- GitHub: https://github.com/nakranidrashti
- LinkedIn: https://linkedin.com/in/nakrani-drashti-390039342

## Live Application

[Women’s Clothing Intelligence & Recommendation System](https://womensclothingapp-b8wwyzbv23ovy6zugh98pk.streamlit.app/)

---

*This project demonstrates the practical application of Data Science, Machine Learning, NLP, and interactive data applications in the fashion retail domain.*