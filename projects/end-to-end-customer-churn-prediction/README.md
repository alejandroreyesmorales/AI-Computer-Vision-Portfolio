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

---

## Model Selection Strategy

Two classification algorithms were evaluated to identify the most suitable model for customer churn prediction:

- **Logistic Regression**
- **XGBoost**

Model selection was performed exclusively using the original training set (80% of the dataset), while the independent test set (20%) remained completely isolated.

### Cross-Validation Strategy

A stratified five-fold cross-validation strategy was implemented using `StratifiedKFold` with the following configuration:

| Parameter | Value |
|---|---|
| Cross-validation strategy | StratifiedKFold |
| Number of folds | 5 |
| Shuffling | Enabled |
| Random state | 42 |
| Training dataset | 5,634 samples |
| Test dataset | 1,409 samples |

For each fold:

1. Four folds were used to train the model.
2. The remaining fold was used for validation.
3. Training Accuracy and Validation Accuracy were calculated.
4. The process was repeated until all five folds had been used for validation.

The preprocessing pipeline was fitted independently within each fold. This ensured that imputation, numerical scaling, and categorical encoding were learned exclusively from the corresponding training folds, preventing data leakage.

The mean and standard deviation of Training Accuracy and Validation Accuracy were calculated across the five folds.

**Mean Validation Accuracy was defined as the exclusive model selection criterion.** Training Accuracy and the difference between training and validation performance were used only to analyze model generalization and potential overfitting.

### Cross-Validation Results

| Model | Mean Train Accuracy | Mean Validation Accuracy |
|---|---:|---:|
| Logistic Regression | 80.63% ± 0.36% | **80.21% ± 1.30%** |
| XGBoost | 86.21% ± 0.35% | 80.00% ± 1.15% |

### Model Selection Decision

Logistic Regression was selected as the final model because it achieved the highest mean validation accuracy across the five folds.

- **Logistic Regression:** 80.21%
- **XGBoost:** 80.00%

The difference was approximately 0.21 percentage points in favor of Logistic Regression.

Although XGBoost achieved higher training accuracy, its validation accuracy was slightly lower. This indicates a larger training-validation gap and suggests a greater tendency to overfit under the evaluated configuration.

Based exclusively on the predefined selection criterion, Logistic Regression was selected for final model training.

The independent test set was not used during this selection process.

---

## Final Model Training

After completing the model selection process, Logistic Regression was selected as the final classification algorithm.

The selected model was retrained using the entire original training set, consisting of 5,634 customer records.

The complete preprocessing and classification pipeline was fitted on the training data. This ensured that all preprocessing transformations were learned from the full training set before being applied to unseen customer data.

### Training Configuration

| Parameter | Value |
|---|---|
| Selected algorithm | Logistic Regression |
| Training samples | 5,634 |
| Input features | 19 |
| Regularization | L2 |
| Solver | L-BFGS |
| Maximum iterations | 1,000 |
| Random state | 42 |
| Test set used | No |

### Model Artifact and Metadata

After training, the complete machine learning pipeline was serialized using Joblib.

The following artifacts were generated:

- `final_model.joblib`: Serialized preprocessing and classification pipeline.
- `training_metadata.json`: Metadata containing the selected model, training configuration, sample count, and model selection results.

The trained pipeline was also logged to MLflow as part of the final training experiment.

The test set remained completely isolated throughout this process and was not accessed during final model training.

This trained pipeline was subsequently used for technical validation and independent test evaluation.

---

## Final Model Evaluation

After completing final model training, the selected Logistic Regression pipeline was evaluated using the independent test set, consisting of 1,409 customer records.

This evaluation provides an estimate of the model's generalization performance on previously unseen customer data.

### Test Set Performance

The final model achieved the following results:

| Metric | Result |
|---|---:|
| Accuracy | **80.55%** |
| Precision | 65.72% |
| Recall | 55.88% |
| F1-score | 60.40% |
| ROC-AUC | 84.19% |
| PR-AUC (Average Precision) | 63.34% |

### Confusion Matrix

The confusion matrix summarizes the model's classification results on the independent test set.

| | Predicted: No Churn | Predicted: Churn |
|---|---:|---:|
| Actual: No Churn | 926 | 109 |
| Actual: Churn | 165 | 209 |

![Final Model Confusion Matrix](artifacts/final_evaluation/confusion_matrix.png)

### Performance Interpretation

The model achieved an overall accuracy of 80.55%, correctly classifying approximately 80.55% of customers in the test set.

For the churn class:

- **Precision (65.72%):** Of all customers predicted as churners, 65.72% actually discontinued the service.
- **Recall (55.88%):** The model identified 55.88% of all customers who actually churned.
- **F1-score (60.40%):** Represents the balance between precision and recall.
- **ROC-AUC (84.19%):** Indicates the model's ability to distinguish between churn and non-churn customers across different classification thresholds.
- **PR-AUC (63.34%):** Provides an additional assessment of the model's performance on the positive churn class.

The confusion matrix shows that 209 churn customers were correctly identified, while 165 actual churn customers were classified as non-churn.

These results provide a baseline for future improvements, particularly in increasing the model's ability to identify customers at risk of leaving.

No additional model selection or hyperparameter tuning was performed using the test results.

### Evaluation Artifacts

The following outputs were generated and preserved:

- `artifacts/final_evaluation/evaluation_results.json`
- `artifacts/final_evaluation/confusion_matrix.png`

---

## MLflow Experiment Tracking

MLflow was integrated into the project to track machine learning experiments, record model configurations, and maintain a reproducible training history.

Two separate experiments were created to organize the modeling workflow:

### 1. Customer Churn Model Selection

The model selection experiment tracked the evaluation of Logistic Regression and XGBoost using five-fold stratified cross-validation.

The following information was recorded:

- Model hyperparameters.
- Training Accuracy for each fold.
- Validation Accuracy for each fold.
- Mean and standard deviation of Training Accuracy.
- Mean and standard deviation of Validation Accuracy.
- Model selection information.

### 2. Customer Churn Final Training

After selecting Logistic Regression, a separate experiment was created to track the final training process.

The experiment recorded:

- Selected model configuration.
- Cross-validation performance results.
- Final training metadata.
- Serialized machine learning pipeline.

### Tracking Configuration

During local development, MLflow was configured with a SQLite backend to persist experiment information.

The local MLflow interface was used to inspect experiment runs, compare model performance, and review recorded parameters and metrics.

This integration provides experiment traceability and establishes a foundation for extending experiment tracking to AWS-based training workflows.

---

## Project Structure

The project is organized into modular components to separate data processing, model training, evaluation, experiment outputs, and future deployment infrastructure.

```text
end-to-end-customer-churn-prediction/
│
├── api/                            # Future FastAPI inference service
│
├── artifacts/
│   ├── model_selection/
│   │   ├── model_selection_results.csv
│   │   ├── model_selection_results.json
│   │   └── best_model_selection.json
│   │
│   ├── final_model/
│   │   └── training_metadata.json
│   │
│   └── final_evaluation/
│       ├── confusion_matrix.png
│       └── evaluation_results.json
│
├── configs/                        # Configuration files
│
├── data/
│   ├── external/
│   ├── processed/
│   └── raw/
│
├── infrastructure/
│   └── aws/                        # Future AWS infrastructure
│
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
│
├── scripts/
│   ├── download_data.py
│   ├── test_preprocessing.py
│   └── validate_processed_data.py
│
├── src/
│   ├── data/
│   │   └── preprocessing.py
│   │
│   ├── evaluation/
│   │   ├── validate_final_model.py
│   │   └── evaluate_final_model.py
│   │
│   └── training/
│       ├── model_selection.py
│       └── train_final_model.py
│
├── .env.example
├── README.md
└── requirements.txt
```

### Project Organization

- **`data/`**: Dataset storage, including raw, processed, and external data.
- **`notebooks/`**: Exploratory data analysis and experimentation.
- **`scripts/`**: Utility scripts for dataset acquisition and preprocessing validation.
- **`src/data/`**: Data loading, cleaning, and preprocessing pipelines.
- **`src/training/`**: Cross-validation model selection and final model training.
- **`src/evaluation/`**: Technical validation and independent model evaluation.
- **`artifacts/`**: Model selection results, final evaluation outputs, and training metadata.
- **`api/`**: Reserved for the future inference API.
- **`configs/`**: Reserved for project and deployment configuration files.
- **`infrastructure/aws/`**: Reserved for AWS infrastructure definitions.

### Version Control Strategy

Git is used to version source code, configuration files, documentation, and selected experiment outputs.

Large or environment-specific files are excl---

## Project Structure

The project is organized into modular components to separate data processing, model training, evaluation, experiment outputs, and future deployment infrastructure.

```text
end-to-end-customer-churn-prediction/
│
├── api/                            # Future FastAPI inference service
│
├── artifacts/
│   ├── model_selection/
│   │   ├── model_selection_results.csv
│   │   ├── model_selection_results.json
│   │   └── best_model_selection.json
│   │
│   ├── final_model/
│   │   └── training_metadata.json
│   │
│   └── final_evaluation/
│       ├── confusion_matrix.png
│       └── evaluation_results.json
│
├── configs/                        # Configuration files
│
├── data/
│   ├── external/
│   ├── processed/
│   └── raw/
│
├── infrastructure/
│   └── aws/                        # Future AWS infrastructure
│
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
│
├── scripts/
│   ├── download_data.py
│   ├── test_preprocessing.py
│   └── validate_processed_data.py
│
├── src/
│   ├── data/
│   │   └── preprocessing.py
│   │
│   ├── evaluation/
│   │   ├── validate_final_model.py
│   │   └── evaluate_final_model.py
│   │
│   └── training/
│       ├── model_selection.py
│       └── train_final_model.py
│
├── .env.example
├── README.md
└── requirements.txt
```

### Project Organization

- **`data/`**: Dataset storage, including raw, processed, and external data.
- **`notebooks/`**: Exploratory data analysis and experimentation.
- **`scripts/`**: Utility scripts for dataset acquisition and preprocessing validation.
- **`src/data/`**: Data loading, cleaning, and preprocessing pipelines.
- **`src/training/`**: Cross-validation model selection and final model training.
- **`src/evaluation/`**: Technical validation and independent model evaluation.
- **`artifacts/`**: Model selection results, final evaluation outputs, and training metadata.
- **`api/`**: Reserved for the future inference API.
- **`configs/`**: Reserved for project and deployment configuration files.
- **`infrastructure/aws/`**: Reserved for AWS infrastructure definitions.

### Version Control Strategy

Git is used to version source code, configuration files, documentation, and selected experiment outputs.

Large or environment-specific files are excluded from version control, including:

- Raw and processed datasets.
- Serialized model binaries.
- Python virtual environments.
- Local MLflow database files.
- Temporary files and logs.

Model selection results, final evaluation metrics, confusion matrix, and final training metadata are retained in the repository to document the experimental results and support reproducibility.uded from version control, including:

- Raw and processed datasets.
- Serialized model binaries.
- Python virtual environments.
- Local MLflow database files.
- Temporary files and logs.

Model selection results, final evaluation metrics, confusion matrix, and final training metadata are retained in the repository to document the experimental results and support reproducibility.

---

## Local Development Setup

### Requirements

- Python 3.12
- Git
- Visual Studio Code (recommended)

### 1. Clone the Repository

From the repository root:

```bash
git clone https://github.com/alejandroreyesmorales/AI-Computer-Vision-Portfolio.git
cd AI-Computer-Vision-Portfolio/projects/end-to-end-customer-churn-prediction
```

### 2. Create and Activate the Virtual Environment

```bash
python3.12 -m venv .venv-AWS-ML
source .venv-AWS-ML/bin/activate
```

### 3. Install Dependencies

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Verify package compatibility:

```bash
python -m pip check
```

### 4. Download the Dataset

The dataset is publicly available on Kaggle:

[IBM Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The original CSV file is expected at:

```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The project includes a dataset acquisition script:

```bash
python scripts/download_data.py
```

### 5. Run the Preprocessing Workflow

Execute the preprocessing validation scripts:

```bash
python scripts/test_preprocessing.py
python scripts/validate_processed_data.py
```

### 6. Run Model Selection

Execute the five-fold stratified cross-validation experiments:

```bash
python -m src.training.model_selection
```

This process evaluates Logistic Regression and XGBoost and records the results in MLflow.

### 7. Train the Final Model

After model selection:

```bash
python -m src.training.train_final_model
```

The selected Logistic Regression pipeline is trained using the complete training set.

### 8. Validate the Final Model

Run the technical validation:

```bash
python -m src.evaluation.validate_final_model
```

### 9. Evaluate the Final Model

The independent test evaluation is performed after final model training:

```bash
python -m src.evaluation.evaluate_final_model
```

This step calculates the final classification metrics and generates the confusion matrix.

**Note:** The final test evaluation should not be used to select or tune the model. It is intended exclusively to assess the generalization performance of the already selected and trained pipeline.

### 10. Launch the MLflow Interface

To inspect the recorded experiments, start the local MLflow server:

```bash
mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --host 127.0.0.1 \
  --port 5000 \
  --allowed-hosts "localhost,localhost:5000,127.0.0.1,127.0.0.1:5000"
```

Open the following address in your browser:

```text
http://127.0.0.1:5000
```

---

## AWS Cloud Architecture

The next development phase will extend the locally validated machine learning pipeline into a cloud-based architecture using Amazon Web Services (AWS).

The objective is to operationalize the trained model through managed training infrastructure, model versioning, containerized inference, and serverless deployment.

### Planned AWS Components

| Service / Technology | Responsibility |
|---|---|
| Amazon S3 | Store datasets, model artifacts, and training outputs |
| Amazon SageMaker | Execute managed machine learning training jobs |
| MLflow | Track experiments and training metrics |
| SageMaker Model Registry | Manage model versions and approval workflows |
| FastAPI | Provide the model inference API |
| Docker | Containerize the inference application |
| Amazon ECR | Store and manage Docker images |
| AWS Lambda | Execute serverless model inference |
| Amazon API Gateway | Expose the inference API through HTTP endpoints |
| Amazon CloudWatch | Monitor application execution and logs |
| GitHub Actions | Automate testing and CI/CD workflows |

### Planned Machine Learning Workflow

The cloud training workflow will follow these steps:

1. Upload the dataset and required training files to Amazon S3.
2. Submit a SageMaker Training Job using the project training code.
3. Track training experiments and evaluation metrics using MLflow.
4. Register the resulting model in SageMaker Model Registry.
5. Review and approve the selected model version for deployment.

### Planned Inference Architecture

The inference service will expose an HTTP API to receive customer information and return churn predictions.

The planned request flow is:

1. A client sends customer information through an HTTP request.
2. Amazon API Gateway receives the request.
3. AWS Lambda executes the containerized inference application.
4. The FastAPI application loads the approved model artifact.
5. The model generates a churn prediction and its associated probability.
6. The API returns the prediction results to the client.

The inference response will be designed to provide useful information for customer risk assessment and retention prioritization.

### CI/CD and Monitoring

GitHub Actions will be integrated to automate software validation and deployment workflows.

Amazon CloudWatch will be used to monitor application logs and execution behavior, providing visibility into the deployed inference service.

### Architecture Development Status

The AWS architecture described in this section represents the planned deployment approach. The local preprocessing, model selection, final training, and independent evaluation stages have been completed.

AWS infrastructure, cloud training, API deployment, and CI/CD integration will be implemented in subsequent development stages.