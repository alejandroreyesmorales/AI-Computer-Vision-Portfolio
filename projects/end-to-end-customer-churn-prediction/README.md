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

The next development phase will extend the locally developed and evaluated machine learning workflow into a cloud-based architecture using Amazon Web Services (AWS).

The main objective is to build an end-to-end machine learning solution that uses Amazon SageMaker for model training and experiment tracking, Amazon S3 for data and model artifact storage, and a serverless inference architecture based on AWS Lambda and Amazon API Gateway.

The cloud implementation will follow MLOps principles, including reproducible training workflows, experiment tracking, model versioning, deployment automation, and application monitoring.

### Planned AWS Components

| Service / Technology | Responsibility |
|---|---|
| Amazon S3 | Store datasets, model artifacts, training outputs, and evaluation results |
| Amazon SageMaker | Execute managed machine learning training jobs and model evaluation |
| MLflow | Track training experiments, parameters, metrics, and model artifacts |
| SageMaker Model Registry | Manage model versions and model approval workflows |
| Docker | Package the inference application and its dependencies |
| Amazon ECR | Store and manage container images used by AWS Lambda |
| AWS Lambda | Execute serverless model inference |
| Amazon API Gateway | Expose the inference service through HTTP endpoints |
| Amazon CloudWatch | Monitor application execution, logs, and operational behavior |
| GitHub Actions | Automate software validation and CI/CD workflows |

### Planned Machine Learning Workflow

The cloud training workflow will be implemented using Amazon SageMaker and will follow these steps:

1. Store the dataset and required training files in Amazon S3.
2. Configure and execute SageMaker Training Jobs using the project's training code.
3. Evaluate candidate machine learning models using a consistent experimental methodology.
4. Track model parameters, training metrics, and evaluation results using MLflow.
5. Select the best-performing model based on the defined evaluation criteria.
6. Store the selected model artifacts in Amazon S3.
7. Register the selected model version in SageMaker Model Registry.
8. Review and approve the model version before making it available for deployment.

The cloud training process will be independent of the local experimental training workflow. The model deployed in AWS will be trained and selected through the SageMaker workflow.

### Planned Inference Architecture

The production inference service will use a serverless architecture based on AWS Lambda and Amazon API Gateway.

The model will be trained through Amazon SageMaker, and its resulting artifact will be made available to the inference application for prediction requests.

The planned request flow is:

1. A client sends customer information through an HTTP request.
2. Amazon API Gateway receives and routes the request.
3. AWS Lambda executes the inference application using a container image stored in Amazon ECR.
4. The Lambda application loads the approved model artifact from Amazon S3 when required.
5. The application preprocesses the customer information using the same preprocessing pipeline used during model training.
6. The model generates the customer churn probability and prediction.
7. The application assigns a customer risk category based on the prediction probability.
8. The API returns the prediction results to the client.

The inference response will be designed to provide useful information for customer risk assessment and retention prioritization.

The production inference architecture will be implemented independently of the local FastAPI prototype. The local API will remain part of the project's development and experimentation history, while AWS Lambda and API Gateway will provide the cloud-based inference service.

### CI/CD and Monitoring

GitHub Actions will be integrated to automate software validation and deployment workflows.

The CI/CD workflow will progressively incorporate:

- Source code validation.
- Automated testing.
- Docker image building.
- Container image publishing to Amazon ECR.
- Deployment updates for the AWS Lambda inference application.

Amazon CloudWatch will be used to monitor application logs, Lambda execution, errors, and operational behavior.

These components will provide visibility into the deployed inference service and support the maintenance of the cloud-based application.

### Architecture Development Status

The project has completed its initial local machine learning development and evaluation stages, including:

- Dataset acquisition and preprocessing.
- Exploratory data analysis.
- Model selection using stratified cross-validation.
- Final local model training and independent test evaluation.
- MLflow experiment tracking in the local development environment.
- Probability calibration analysis.
- Customer risk segmentation.
- Individual and global model explainability using SHAP.
- Development and validation of a local inference API.

The local model and inference API serve as experimental development artifacts and are not considered the final production deployment.

The AWS implementation is the next development phase. It will include:

- SageMaker-based model training and evaluation.
- Cloud experiment tracking and model version management.
- Model registration and approval workflows.
- Containerized serverless inference using AWS Lambda and Amazon ECR.
- HTTP API exposure through Amazon API Gateway.
- Cloud monitoring with Amazon CloudWatch.
- CI/CD integration using GitHub Actions.

The final objective is to deliver a reproducible, scalable, and maintainable end-to-end customer churn prediction solution using AWS services and MLOps practices.
## Probability Calibration Analysis

Beyond classification performance, probability calibration was analyzed to assess whether the predicted churn probabilities accurately reflect the observed frequency of customer churn.

A well-calibrated model provides more reliable probability estimates, which are particularly useful for customer risk segmentation and retention prioritization.

### Calibration Methodology

Probability calibration was evaluated using out-of-fold (OOF) predictions generated exclusively from the original training dataset.

The following strategy was implemented:

- Five-fold stratified cross-validation.
- Out-of-fold probability predictions using the selected Logistic Regression pipeline.
- Each customer received a probability prediction from a model that had not been trained on that customer's fold.
- The independent test set was not used during this analysis.

### Calibration Results

| Metric | Result |
|---|---:|
| Brier Score | **0.1351** |
| Baseline Brier Score | 0.1949 |
| Log Loss | 0.4167 |
| Training Churn Prevalence | 26.54% |

The model achieved a Brier Score of 0.1351, outperforming the baseline Brier Score of 0.1949 based on the overall training-set churn prevalence.

This represents an approximately 30.7% reduction in Brier Score relative to the baseline.

### Calibration Curve

![Probability Calibration Curve](artifacts/probability_calibration/calibration_curve.png)

The calibration curve compares the average predicted churn probability with the observed churn frequency across probability intervals.

The results indicate that the model provides useful probability estimates, with some deviations between predicted and observed frequencies across individual intervals.

### Evaluation Artifacts

The following outputs were generated:

- `artifacts/probability_calibration/oof_predictions.csv`
- `artifacts/probability_calibration/calibration_metrics.json`
- `artifacts/probability_calibration/calibration_curve.png`

**Note:** This analysis evaluates probability calibration using training out-of-fold predictions. Independent calibration assessment on unseen data remains a separate validation step.

---

## Customer Risk Segmentation

To translate individual churn probabilities into actionable customer risk categories, an exploratory risk segmentation analysis was performed using out-of-fold predictions from the training dataset.

The objective was to group customers into three risk levels based on their estimated probability of churn.

### Risk Classification Thresholds

The following initial probability thresholds were established:

| Risk Level | Probability Range |
|---|---|
| Low | P(churn) < 0.187 |
| Medium | 0.187 <= P(churn) < 0.395 |
| High | P(churn) >= 0.395 |

These thresholds were selected based on the observed probability distribution and churn rates across ten exploratory probability segments.

### Risk Profile Results

| Risk Level | Customers | Customer Distribution | Observed Churn Rate | Mean Predicted Probability |
|---|---:|---:|---:|---:|
| Low | 2,823 | 50.11% | 6.70% | 6.21% |
| Medium | 1,123 | 19.93% | 27.43% | 27.99% |
| High | 1,688 | 29.96% | 59.12% | 59.65% |

### Risk Profile Visualization

![Customer Risk Profile](artifacts/risk_analysis/risk_profile_churn_rates.png)

The results show a clear separation between the three risk categories:

- **Low Risk:** Customers in this segment exhibit a relatively low observed churn rate.
- **Medium Risk:** Customers show an observed churn rate close to the overall training-set churn prevalence.
- **High Risk:** Customers exhibit a substantially higher observed churn rate, making this segment particularly relevant for retention prioritization.

The High Risk segment contains approximately 29.96% of customers while accounting for 66.76% of observed churners in the training out-of-fold predictions.

### Business Interpretation

The risk segmentation provides a practical mechanism for prioritizing customer retention efforts.

Potential applications include:

1. Monitoring customers classified as High Risk.
2. Prioritizing retention campaigns based on estimated churn probability.
3. Identifying customers requiring additional engagement.
4. Allocating retention resources according to customer risk levels.

### Evaluation Artifacts

- `artifacts/risk_analysis/risk_profile_summary.csv`
- `artifacts/risk_analysis/risk_profile_metadata.json`
- `artifacts/risk_analysis/risk_profile_churn_rates.png`
- `artifacts/risk_analysis/risk_segment_summary.csv`
- `artifacts/risk_analysis/probability_distribution.png`
- `artifacts/risk_analysis/churn_rate_by_segment.png`

**Note:** The thresholds are exploratory and derived from training out-of-fold predictions. They have not been optimized using business costs or retention benefits, nor independently validated on the test set.


---

## Model Explainability with SHAP

Model explainability was incorporated to understand the contribution of individual customer attributes to churn predictions.

SHAP (SHapley Additive exPlanations) was used to interpret the Logistic Regression model at both individual and global levels.

The analysis was performed using the trained preprocessing and classification pipeline.

### Explainability Methodology

The implementation used:

- SHAP LinearExplainer.
- A background dataset containing 100 randomly selected training observations.
- The fitted preprocessing pipeline.
- Grouped SHAP contributions mapped back to the 19 original customer features.

The 45 transformed features generated by preprocessing were aggregated into their corresponding original input variables.

This approach allows explanations to be presented using meaningful customer attributes instead of individual one-hot encoded variables.

### Global Feature Importance

Global feature importance was calculated as the mean absolute grouped SHAP contribution across 1,000 randomly sampled training observations.

The five most influential original features were:

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | tenure | 1.0981 |
| 2 | InternetService | 0.5826 |
| 3 | MonthlyCharges | 0.5133 |
| 4 | Contract | 0.5002 |
| 5 | TotalCharges | 0.4394 |

![Global SHAP Feature Importance](artifacts/shap_analysis/shap_global_importance.png)

![Global SHAP Summary](artifacts/shap_analysis/shap_global_summary.png)

### Individual Customer Explainability

The implementation also supports individual customer explanations.

For each prediction, SHAP contributions are grouped by original customer feature and separated into:

- Factors increasing the estimated churn risk.
- Factors reducing the estimated churn risk.

The explanations are ranked according to the magnitude and direction of their contributions.

### SHAP Additive Validation

The implementation verifies the additive reconstruction property of SHAP values in the model's log-odds space.

The reconstructed model output is compared with the Logistic Regression decision function to ensure numerical consistency.

The initial individual explanation achieved an absolute reconstruction error of approximately zero.

### Interpretation and Limitations

SHAP values represent model attribution in log-odds space and should not be interpreted as direct changes in churn probability.

These contributions describe how the trained model uses customer features to produce predictions. They do not establish causal relationships between customer attributes and churn.

### Explainability Artifacts

- `artifacts/shap_analysis/shap_global_importance.csv`
- `artifacts/shap_analysis/shap_global_importance.png`
- `artifacts/shap_analysis/shap_global_summary.png`

The individual explainability workflow is implemented in:

- `src/evaluation/explain_predictions.py`

---

## Local Inference API Development

A local inference API was developed using FastAPI to validate the integration between the trained machine learning pipeline, probability predictions, risk classification, and SHAP-based explainability.

This implementation served as a functional prototype for defining the expected prediction request and response structure before developing the AWS production inference architecture.

### API Architecture

The local API loads the serialized Logistic Regression pipeline and initializes the SHAP explainer during application startup.

The inference workflow follows these steps:

1. Receive customer information through an HTTP request.
2. Validate the input using Pydantic schemas.
3. Apply the fitted preprocessing pipeline.
4. Generate the customer churn probability.
5. Produce a binary churn prediction.
6. Assign a customer risk category.
7. Calculate individual SHAP contributions.
8. Return the prediction and its explanations as JSON.

### Implemented Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API availability and model loading status. |
| POST | `/predict` | Generates churn predictions and SHAP explanations. |

Interactive API documentation is provided through the automatically generated Swagger interface at `/docs`.

### Prediction Response

The prediction endpoint returns:

- Churn probability.
- Binary churn prediction.
- Customer risk classification.
- Five factors increasing churn risk.
- Five factors reducing churn risk.

### Example Prediction

An example customer profile produced the following result:

| Output | Result |
|---|---:|
| Churn Probability | 63.24% |
| Binary Prediction | 1 |
| Risk Level | High |

The response also included individual SHAP contributions identifying the customer attributes associated with the prediction.

### Development Status

The local API was successfully executed and tested.

Both endpoints returned successful responses, and the prediction endpoint generated the expected probability, risk classification, and SHAP explanations.

**Important:** This API is a local prototype and is not the AWS production inference service. The production model will be trained and selected using Amazon SageMaker, and the AWS inference architecture will be implemented separately using AWS Lambda and Amazon API Gateway.
