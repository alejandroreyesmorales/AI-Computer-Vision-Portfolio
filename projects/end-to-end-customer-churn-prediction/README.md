# End-to-End Customer Churn Prediction

### An AWS-Powered Machine Learning Solution for Customer Churn Prediction, Risk Assessment, and Retention Prioritization

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-Cloud_Architecture-orange?logo=amazonaws&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Predictive_Analytics-green)
![MLOps](https://img.shields.io/badge/MLOps-Experiment_Tracking-purple)
![Status](https://img.shields.io/badge/Project-In_Development-yellow)

---

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Losing existing customers can negatively impact recurring revenue, customer lifetime value, and long-term business growth.

This project aims to develop an end-to-end machine learning solution to predict customer churn, assess customer risk, and support data-driven customer retention strategies.

Using the IBM Telco Customer Churn dataset, the solution will combine predictive modeling, model explainability, and AWS cloud services to transform customer data into actionable business insights.

The project follows an end-to-end MLOps approach, covering data preparation, model development, experiment tracking, model management, API deployment, and CI/CD automation.

### Project Goals

- Predict the probability of customer churn.
- Identify customers with elevated churn risk.
- Understand the factors contributing to individual predictions.
- Support customer retention prioritization.
- Build a reproducible machine learning workflow.
- Deploy and operationalize the solution using AWS services.

---

## Dataset Description

This project uses the **IBM Telco Customer Churn dataset**, publicly available on Kaggle.

The dataset contains customer demographic information, subscribed telecommunications services, account details, billing information, and customer churn status.

### Dataset Overview

| Attribute | Description |
|---|---|
| Dataset | IBM Telco Customer Churn |
| Source | Kaggle |
| Total customers | 7,043 |
| Total columns | 21 |
| Target variable | `Churn` |
| Unique customer IDs | 7,043 |
| Churned customers | 1,869 |
| Retained customers | 5,174 |

### Dataset Source

[IBM Telco Customer Churn – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

**Original filename:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`

### Target Variable

The target variable is `Churn`, which identifies whether a customer discontinued the service:

- `Yes`: Customer churned.
- `No`: Customer remained with the service.

---

## Exploratory Data Analysis (EDA)

An exploratory data analysis was conducted to understand customer characteristics, identify patterns associated with churn, and uncover potential business opportunities for customer retention.

The analysis included target distribution, numerical feature distributions, categorical feature comparisons, and correlation analysis.

### 1. Customer Churn Distribution

The dataset contains 7,043 customers, of which 1,869 (26.54%) discontinued the service, while 5,174 (73.46%) remained.

![Customer Churn Distribution](reports/figures/churn_distribution.png)

The target variable presents a moderate class imbalance. This will be considered during model development and evaluation, particularly when assessing the model's ability to identify customers who churn.

### 2. Numerical Feature Distributions

The distributions of customer tenure and monthly charges provide an initial understanding of customer behavior and billing characteristics.

![Numerical Feature Distributions](reports/figures/numerical_distributions.png)

- **Tenure:** Customer tenure ranges from 0 to 72 months, with an average of approximately 32.37 months.
- **Monthly Charges:** Monthly charges range from 18.25 to 118.75, with an average of approximately 64.76.

### 3. Numerical Features by Churn

Comparing numerical features across churn categories reveals differences in customer tenure and monthly charges.

![Numerical Features by Churn](reports/figures/numerical_features_by_churn.png)

Key observations:

- Customers who churned had a median tenure of approximately 10 months, compared with 38 months for customers who remained.
- Customers who churned showed higher median monthly charges (approximately 80) compared with non-churned customers (approximately 64).

These patterns suggest that shorter customer tenure and higher monthly charges are associated with customer churn.

### 4. Customer Churn Rate by Contract Type

Contract type shows a substantial association with customer churn.

![Customer Churn Rate by Contract Type](reports/figures/churn_rate_by_contract.png)

Key observations:

- Month-to-month contracts have the highest churn rate (42.71%).
- One-year contracts show a churn rate of 11.27%.
- Two-year contracts have the lowest churn rate (2.83%).

Customers with month-to-month contracts represent a particularly important segment for retention initiatives.

### 5. Customer Churn Rate by Internet Service

Customer churn rates also differ across Internet service categories.

![Customer Churn Rate by Internet Service](reports/figures/churn_rate_by_internet_service.png)

Key observations:

- Fiber optic customers show the highest churn rate (41.89%).
- DSL customers have a churn rate of 18.96%.
- Customers without Internet service have the lowest churn rate (7.40%).

The Fiber optic segment deserves further investigation to understand the factors associated with its higher churn rate.

### 6. Customer Churn Rate by Payment Method

Payment method also reveals relevant differences in customer churn.

![Customer Churn Rate by Payment Method](reports/figures/churn_rate_by_payment_method.png)

Key observations:

- Electronic check users have the highest churn rate (45.29%).
- Mailed check users show a churn rate of 19.11%.
- Bank transfer (automatic) users have a churn rate of 16.71%.
- Credit card (automatic) users show the lowest churn rate (15.24%).

These results suggest that payment method may provide useful information for identifying customers at risk of churn.

### 7. Customer Churn Rate by Additional Services

Additional services such as online security and technical support show relevant differences in customer churn.

![Customer Churn Rate by Additional Services](reports/figures/churn_rate_by_additional_services.png)

Key observations:

- Customers without OnlineSecurity have a churn rate of 41.77%, compared with 14.61% among customers with the service.
- Customers without TechSupport have a churn rate of 41.64%, compared with 15.17% among customers with the service.

The absence of these additional services is associated with substantially higher churn rates. These patterns may help identify opportunities for customer retention strategies.

### 8. Customer Churn Rate by Tenure Group

Customer tenure is another important characteristic associated with churn.

![Customer Churn Rate by Tenure Group](reports/figures/churn_rate_by_tenure_group.png)

Key observations:

- Customers with 0–12 months of tenure have the highest churn rate (47.4%).
- Customers with 13–24 months show a churn rate of 28.7%.
- Customers with 25–48 months show a churn rate of 20.4%.
- Customers with 49–72 months have the lowest churn rate (9.5%).

The results highlight the first year of the customer relationship as an important period for retention initiatives.

### 9. Numerical Feature Correlation Analysis

A correlation analysis was performed to examine linear relationships between numerical features.

![Numerical Correlation Matrix](reports/figures/numerical_correlation_matrix.png)

Key observations:

- SeniorCitizen and tenure show a correlation of 0.02.
- SeniorCitizen and MonthlyCharges show a correlation of 0.22.
- tenure and MonthlyCharges show a correlation of 0.25.

The numerical features exhibit relatively weak linear correlations with one another.

This analysis is limited to numerical feature relationships and does not establish their predictive importance for customer churn.

### EDA Summary

The exploratory analysis identified several customer characteristics associated with higher churn rates, particularly:

- Month-to-month contracts.
- Electronic check payments.
- Fiber optic Internet service.
- Lack of online security and technical support.
- Short customer tenure.
- Higher median monthly charges among churned customers.

These findings provide useful business context for the predictive modeling stage.

All observations are descriptive and will be further evaluated through machine learning models to assess their predictive value.

---

## Key Business Insights

The exploratory data analysis revealed several customer segments with substantially different churn rates. These findings can help guide customer retention strategies and prioritize customers for further risk assessment.

### High-Risk Customer Segments

| Customer Characteristic | Observed Churn Rate |
|---|---:|
| Electronic check payment | 45.29% |
| 0–12 months of tenure | 47.40% |
| Month-to-month contract | 42.71% |
| Fiber optic Internet service | 41.89% |
| No OnlineSecurity | 41.77% |
| No TechSupport | 41.64% |

### Potential Retention Opportunities

Based on these observations, the following business initiatives could be explored:

1. **Early Customer Engagement:** Strengthen onboarding and customer follow-up during the first 12 months.
2. **Contract Retention:** Explore incentives for month-to-month customers to adopt longer-term contracts.
3. **Service Optimization:** Investigate customer satisfaction among Fiber optic subscribers.
4. **Additional Service Bundles:** Evaluate whether offering OnlineSecurity and TechSupport packages could improve customer retention.
5. **Payment Experience:** Investigate the high churn rate among Electronic check users and evaluate alternative payment options.

### From Insights to Predictive Decisions

Descriptive analysis identifies patterns across customer segments, but it cannot determine the churn probability of an individual customer.

The next stage will use machine learning models to estimate individual churn probabilities, classify customer risk, and support more targeted retention decisions.

These proposed initiatives are hypotheses for business evaluation, not proven causal effects.

---

## Machine Learning Methodology

The predictive modeling stage will focus on developing and evaluating machine learning models capable of identifying customers at risk of churn.

### Candidate Models

Two classification algorithms will be evaluated:

- **Logistic Regression:** A baseline classification model that provides an interpretable approach to estimating customer churn probabilities.
- **XGBoost:** A gradient boosting algorithm capable of capturing nonlinear relationships and complex interactions between customer features.

### Data Preprocessing

The preprocessing workflow will include:

- Converting the target variable into a binary representation.
- Removing customer identifiers from predictive features.
- Encoding categorical variables.
- Preparing numerical features.
- Handling class imbalance considerations.
- Separating training and testing datasets.

Preprocessing operations will be implemented within reproducible machine learning pipelines to prevent data leakage.

### Model Evaluation

Models will be evaluated using multiple classification metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Reliability of positive churn predictions |
| Recall | Ability to identify customers who churn |
| F1-score | Balance between precision and recall |
| ROC-AUC | Discrimination across classification thresholds |
| PR-AUC | Performance when identifying the minority churn class |

Model selection will consider predictive performance, generalization, interpretability, and business relevance.