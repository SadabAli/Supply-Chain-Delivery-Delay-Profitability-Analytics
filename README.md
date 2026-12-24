# Supply Chain Delivery Performance & Operational Risk Analysis

An end-to-end **Supply Chain Analytics and Machine Learning project** using Python to investigate delivery delays, identify operational bottlenecks, analyze order profitability, and predict late-delivery risks.

The project follows a data-driven approach to understanding supply chain performance, moving from raw data preparation and exploratory analysis to predictive modeling and actionable business recommendations.

---

## Project Overview

In e-commerce and supply chain operations, delayed deliveries can affect customer satisfaction, brand reliability, and business performance.

The objective of this project is to understand why actual shipping times deviate from scheduled delivery windows, identify operational areas associated with higher delivery delays, and evaluate whether historical order data can help identify late-delivery risks.

The analysis focuses on three major questions:

- Where are delivery delays concentrated across shipping modes, geographical regions, and product departments?
- How do delivery delays relate to order profitability and operational performance?
- Can machine learning identify orders associated with a higher risk of late delivery?

## Business Objectives

- Analyze overall delivery performance and establish operational benchmarks.
- Identify shipping modes and geographical regions with higher delay rates.
- Investigate relationships between delivery delays and order profitability.
- Explore temporal patterns across months, weekdays, and order hours.
- Identify potential operational bottlenecks requiring further investigation.
- Develop a classification model to predict the dataset's late-delivery-risk label.
- Translate analytical findings into practical business recommendations.

## Dataset Overview

**Dataset:** DataCo Smart Supply Chain Dataset  
**Source:** Kaggle

The dataset contains order-level information covering customer details, product categories, shipping methods, order dates, delivery performance, and financial metrics.

| Dataset Information | Details |
|---|---|
| Original Records | 180,519 |
| Original Columns | 53 |
| Records After Cleaning | 172,765 |
| Features After Cleaning | 20 |
| Analysis Period | January 2015 – January 2018 |
| Dataset Type | E-commerce Supply Chain |

### Key Data Categories

- **Order Information:** Order dates, order status, and order processing details.
- **Shipping Information:** Shipping mode, scheduled shipping days, and actual shipping time.
- **Customer Information:** Customer segments, cities, and geographical regions.
- **Product Information:** Product categories, departments, and product identifiers.
- **Financial Information:** Sales, discounts, and order-level profitability.

## Tools & Technologies

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Class Imbalance Handling | SMOTE |
| Machine Learning Algorithm | Random Forest Classifier |
| Development Environment | Jupyter Notebook |
| Version Control | Git, GitHub |

## Project Workflow

### 1. Business Problem Understanding

Defined the business problem around delivery performance and operational inefficiencies.

The analysis aims to understand the difference between actual order processing time and scheduled shipping time, identify high-delay segments, and explore predictive approaches for delivery-risk identification.

### 2. Data Loading & Cleaning

Loaded the original dataset and performed data preparation to make it suitable for analysis.

Key activities included:

- Removing irrelevant and sensitive customer information.
- Removing empty, redundant, and constant columns.
- Identifying and removing duplicate records.
- Excluding canceled orders from delivery performance analysis.
- Reducing the dataset from 53 columns to 20 relevant features.

### 3. Feature Engineering

Created additional variables to support business analysis and machine learning.

Key engineered features included:

- **Order Processing Time:** Difference between shipping date and order date.
- **Total Delay:** Difference between actual processing time and scheduled shipping days.
- **Is_Delayed:** Binary indicator identifying orders where total delay is greater than zero.
- **Profitability Flag:** Categorization of orders into profitable, loss-making, and break-even groups.
- **Temporal Features:** Extracted month, weekday, and hour information from order dates.

### 4. Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand delivery performance, profitability, and operational trends.

Key analysis areas:

- Delivery delay distribution.
- Order profitability distribution.
- Relationship between delivery delays and order profit.
- Delivery performance by shipping mode.
- Regional delivery performance.
- Customer segment and department analysis.
- Order status and payment-related patterns.
- Monthly, weekday, and hourly delivery trends.

### 5. Bottleneck & Operational Analysis

Investigated delivery performance across different operational dimensions to identify areas requiring attention.

The analysis focused on:

- Shipping mode performance.
- Geographical delivery patterns.
- Order status and payment review patterns.
- Product department performance.
- Regional operational differences.

This helped identify areas where additional investigation into carrier capacity, payment processing, and order handling may be required.

### 6. Time-Based Analysis

Analyzed delivery delays across different time dimensions to identify potential operational patterns.

- Monthly delivery delay trends.
- Day-of-week performance.
- Hourly order placement patterns.

The objective was to understand whether specific periods were associated with higher delivery delay rates and whether they could support better operational planning.

### 7. Machine Learning – Delivery Risk Prediction

Developed and evaluated Random Forest classification models to predict the original `Late_delivery_risk` target available in the dataset.

**Modeling Approach:**

1. Prepared input features and the target variable.
2. Performed a stratified 80:20 train-test split.
3. Applied frequency encoding to categorical features using training data.
4. Trained and evaluated a baseline Random Forest model.
5. Performed hyperparameter tuning using RandomizedSearchCV with 3-fold stratified cross-validation.
6. Evaluated the tuned model using accuracy, precision, recall, F1-score, and a confusion matrix.
7. Compared baseline and tuned model performance.

**Hyperparameter Tuning:**

Used RandomizedSearchCV to evaluate 25 randomly selected hyperparameter combinations across 3 cross-validation folds, resulting in 75 model fits.

The best-performing configuration was:

| Hyperparameter | Selected Value |
|---|---|
| n_estimators | 100 |
| max_depth | None |
| min_samples_split | 5 |
| min_samples_leaf | 1 |
| max_features | None |
| class_weight | None |

**Model Performance Comparison:**

| Model | Accuracy | Late-Class Precision | Late-Class Recall | F1 Score |
|---|---:|---:|---:|---:|
| Baseline Random Forest | 75.0% | 79.4% | 76.2% | 77.8% |
| **Tuned Random Forest** | **77.1%** | **81.1%** | **78.2%** | **79.7%** |

**Final Tuned Model Evaluation:**

The tuned Random Forest achieved the following results on the held-out test dataset:

- Accuracy: 77.12%
- Precision (Class 1): 81.14%
- Recall (Class 1): 78.25%
- F1-score (Class 1): 79.67%
- Best Cross-Validation F1-score: 77.92%

**Confusion Matrix:**

| Actual / Predicted | Not Late (0) | Late Risk (1) |
|---|---:|---:|
| Not Late (0) | 11,157 | 3,601 |
| Late Risk (1) | 4,306 | 15,489 |

The tuned Random Forest was selected as the final model because it improved performance across all four evaluation metrics compared with the baseline model.

**Important:** The model predicts the original `Late_delivery_risk` dataset label, not the separately engineered EDA delivery-delay flag (`Is_Delayed`). These are two different target definitions.

## Key Analytical Findings

The analysis of 172,765 non-canceled orders revealed several important findings.

### 1. Overall Delivery Performance

- Total analyzed orders: 172,765.
- Late orders: 94,523.
- Delay-based late delivery rate: 54.71%.
- On-time or early orders: 78,242.
- 90th percentile delivery delay: 3 days.

### 2. Shipping Mode Performance

Shipping mode showed the strongest observed difference in delivery delay rates.

| Shipping Mode | Late Delivery Rate |
|---|---:|
| First Class | 100.0% |
| Second Class | 79.8% |
| Standard Class | 39.8% |
| Same Day | 0.0% |

### 3. Regional Analysis

Central Africa recorded the highest regional delivery delay rate at **58.7%**.

Within this region:

- First Class: 100% late.
- Second Class: 82.8% late.
- Payment Review: 80.0% late.
- Pending orders: 69.1% late.

These findings highlight areas for further operational investigation rather than confirmed root causes.

### 4. Profitability Analysis

The profitability distribution showed:

- Profitable orders: 80.7%.
- Loss-making orders: 18.7%.
- Break-even orders: 0.6%.

Approximately $2.1 million in positive order profit was associated with delayed orders. This represents profit generated by the delayed-order group, not a measured financial loss caused by delivery delays.

### 5. Time-Based Findings

Some higher-delay observations included:

- August: 55.4%.
- September: 55.4%.
- December: 55.2%.
- Monday: 55.5%.
- Sunday: 55.2%.
- 8 PM: 57.1%.

The monthly and weekday differences were relatively small, while hourly variation was more noticeable.

## Business Recommendations

Based on the analytical findings, the following actions were identified:

1. **Review Shipping Performance:** Investigate First Class and Second Class carrier performance, delivery commitments, and service-level agreements.

2. **Improve Payment Processing:** Examine regional Payment Review queues, verification delays, and escalation procedures.

3. **Strengthen Capacity Planning:** Investigate seasonal order volumes and carrier capacity during higher-delay months.

4. **Improve Order Handling:** Review inventory availability, warehouse processing, and carrier handoff performance for departments with higher regional delay rates.

5. **Explore Predictive Alerts:** Further develop the classification model into an early-warning solution after validating point-in-time features and future-period performance.

6. **Continuous Model Evaluation:** Explore cross-validation, hyperparameter tuning, probability calibration, and additional operational data to improve model reliability.

## Model Limitations & Future Improvements

Although the classification experiments demonstrated useful predictive signals, several limitations remain:

- The model predicts the original dataset's `Late_delivery_risk` label rather than the engineered delay flag.
- Shipping mode and scheduled shipping days have substantial predictive importance.
- A random stratified split was used instead of a chronological train-test split.
- Hyperparameter tuning and cross-validation were not performed.
- Model probability calibration and threshold optimization remain future work.
- Additional carrier, warehouse, weather, and operational data could improve future analysis.
- The model has not been deployed as a real-time prediction service.

Future improvements will focus on validating the model against future-period data and testing whether predictions can be made using information available at the actual decision time.

## Repository Structure

The suggested repository structure is:

```text
Supply-Chain-Analytics/
│
├── notebooks/
│   └── supply_chain.ipynb
│
├── reports/
│   └── Supply_Chain_Delivery_Performance_Operational_Risk_Report.pdf
│
├── dataset/
│   └── DataCoSupplyChainDataset.csv
│
├── requirements.txt
│
└── README.md
```

*Adjust the folder names and file paths to match your actual GitHub repository.*

## How to Run the Project

**1. Clone the repository**

```bash
git clone <your-github-repository-url>
```

**2. Navigate to the project directory**

```bash
cd Supply-Chain-Analytics
```

**3. Install the required libraries**

```bash
pip install -r requirements.txt
```

**4. Open Jupyter Notebook**

```bash
jupyter notebook
```

**5. Run the notebook**

Open `notebooks/supply_chain.ipynb` and execute the cells sequentially.

Ensure that the dataset is available at the file path specified in the notebook.

## Project Outcomes

This project demonstrates an end-to-end analytical workflow involving:

- Data cleaning and preprocessing.
- Feature engineering.
- Exploratory data analysis.
- Business and operational KPI analysis.
- Delivery bottleneck investigation.
- Time-based trend analysis.
- Classification modeling.
- Model evaluation and interpretation.
- Business recommendations.

The project demonstrates how historical supply chain data can be transformed into meaningful operational insights and how machine learning can support further delivery-risk analysis.

---
