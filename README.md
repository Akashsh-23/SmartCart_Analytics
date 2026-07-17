# SmartCart Analytics: Shopping Cart Abandonment Prediction

An end-to-end Machine Learning project to predict and analyze online shopping cart abandonment behavior. By studying visitor session metrics (such as pages visited, durations, exit rates, and special days), the model predicts whether a visitor will abandon their cart or complete a purchase.

---

## Project Overview

In e-commerce, shopping cart abandonment represents a major source of lost revenue. This project utilizes the Online Shoppers Purchasing Intention Dataset to build and evaluate predictive models. The final pipeline:
1. Performs Exploratory Data Analysis (EDA) to understand session behavior.
2. Performs Feature Engineering to capture visitor engagement and intent.
3. Preprocesses data using custom scikit-learn ColumnTransformers (handling numeric scaling and categorical one-hot encoding).
4. Trains and compares Gaussian Naive Bayes and Decision Tree models.
5. Saves the final trained model and preprocessor pipeline for downstream deployment or dashboard integration.

---

## Repository Structure

```
ShoppingCartAI/
├── data/
│   └── raw/
│       └── online_shoppers_intention.csv  # Dataset containing 12,330 visitor sessions
├── notebooks/
│   └── 01_EDA.ipynb                       # Complete analysis, training, and pipeline notebook
├── models/
│   ├── .gitkeep
│   ├── decision_tree_model.joblib         # Serialized final Decision Tree classifier
│   └── preprocessor.joblib                # Serialized ColumnTransformer preprocessing pipeline
├── src/                                   # Placeholder for modular python scripts
├── dashboard/                             # Placeholder for UI/Dashboard code (e.g., Streamlit)
├── reports/                               # Placeholder for generated analytics reports
├── images/                                # Folder containing model performance visualizations
│   ├── model_performance_comparison.png
│   └── model_performance_table.png
├── .gitignore                             # Standard Python/Jupyter Git exclusion rules
├── requirements.txt                       # Project python dependencies
└── README.md                              # Project documentation (this file)
```

---

## Dataset Description

The project uses the Online Shoppers Intention Dataset containing 12,330 sessions.
The features are divided into:
* **Administrative, Informational, ProductRelated**: Number of pages visited of each category.
* **Administrative_Duration, Informational_Duration, ProductRelated_Duration**: Total time spent in seconds on each page category.
* **BounceRates, ExitRates, PageValues**: Metrics derived from Google Analytics for each page.
* **SpecialDay**: Closeness of the session to a specific holiday or holiday season (e.g., Mother's Day, Valentine's Day).
* **OperatingSystems, Browser, Region, TrafficType**: System and demographic visitor identifiers.
* **VisitorType**: Whether the customer is a New_Visitor, Returning_Visitor, or Other.
* **Weekend**: Boolean indicating if the session occurred on a weekend.
* **Revenue (Target Class)**: Boolean indicating whether the session resulted in a purchase.
  * *Note: The model predicts Abandoned = (~Revenue) to directly target abandonment sessions.*

---

## Feature Engineering & Preprocessing

The notebook features engineering logic to extract richer signals from raw session data:
* **TotalEngagementTime**: Combined duration across administrative, informational, and product-related pages.
* **TotalPagesViewed**: Combined count of pages visited.
* **AvgProductViewTime**: Average time spent per product page.
* **InfoToProductRatio** & **AdminToProductRatio**: Ratios representing visitor search depth relative to product browsing.
* **ReturningCustomer**: Binary indicator mapping if the visitor is a returning customer.
* **HighIntentVisitor**: Boolean flag showing if page values are high and product count is high (strong indicator of purchase intent).

Preprocessing is built into a scikit-learn ColumnTransformer:
* **Categorical Features** (Month, VisitorType): Encoded using OneHotEncoder(handle_unknown="ignore").
* **Numerical Features**: Kept intact using passthrough.

---

## Model Performance & Comparison

Models are trained on an 80/20 stratified split and evaluated for predicting Abandoned = 1 (No Revenue):

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| **Naive Bayes** | 82.04% | 92.01% | 86.23% | 89.03% |
| **Decision Tree (depth=6)** | **89.94%** | **92.07%** | **96.40%** | **94.19%** |

### Performance Visualization

![Model Performance Table](images/model_performance_table.png)

![Model Performance Comparison](images/model_performance_comparison.png)

*The Decision Tree model offers strong recall (96.40%) for identifying abandonment, outperforming the Naive Bayes baseline.*

---

## Getting Started

### Prerequisites
* Python 3.8 or above
* pip package manager

### 1. Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/Akashsh-23/SmartCart_Analytics.git
cd SmartCart_Analytics
pip install -r requirements.txt
```

### 2. Running the Analysis
To explore the analysis and train the models, launch Jupyter Notebook and open notebooks/01_EDA.ipynb:
```bash
jupyter notebook notebooks/01_EDA.ipynb
```

### 3. Loading the Saved Model
You can load the serialized model and preprocessor pipeline in your custom scripts:
```python
import joblib
import pandas as pd

# Load pipeline and model
preprocessor = joblib.load("models/preprocessor.joblib")
model = joblib.load("models/decision_tree_model.joblib")

# Preprocess new data and make predictions
# new_data_processed = preprocessor.transform(new_data)
# predictions = model.predict(new_data_processed)
```
