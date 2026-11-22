# AWS SageMaker Telco Churn Prediction

End-to-end Machine Learning pipeline using AWS SageMaker and S3.

## Project Status
- ✅ Data preparation and preprocessing (Pandas, Scikit-learn)
- ✅ Upload to AWS S3 bucket (`alejandro-sagemaker-churn-bucket`)
- ✅ SageMaker XGBoost training script ready
- ⏳ **Pending:** AWS Service Quota approval for `ml.m5.xlarge` instances to launch the training job.

## 1. Data Preparation
The Telco Customer Churn dataset is downloaded, cleaned, and preprocessed locally. 
- Categorical variables are label-encoded.
- The target variable (`Churn`) is moved to the first column for SageMaker XGBoost compatibility.
- Data is split into train (80%) and test (20%) sets.
- The processed CSVs are uploaded to S3 using `boto3`.

## 2. Model Training
The model is trained using SageMaker's built-in XGBoost algorithm (`xgboost:1.7-1`).
- **Instance:** `ml.m5.xlarge` (Spot instances enabled to reduce costs).
- **Hyperparameters:** `max_depth=5`, `eta=0.2`, `num_round=100`, etc.

*(Note: The training job launch is currently paused while AWS Support approves the Service Quota increase for new accounts).*