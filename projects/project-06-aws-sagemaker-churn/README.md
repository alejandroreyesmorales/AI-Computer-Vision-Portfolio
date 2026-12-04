# AWS SageMaker Telco Churn Prediction

End-to-end Machine Learning pipeline designed for AWS SageMaker and S3, with a local fallback for training due to AWS Service Quota limitations on new accounts.

## Project Status
- ✅ Data preparation and preprocessing (Pandas, Scikit-learn)
- ✅ Upload to AWS S3 bucket (`alejandro-sagemaker-churn-bucket`)
- ✅ SageMaker XGBoost training script ready
- ✅ Local fallback training (Gradient Boosting) 
- ✅ FastAPI inference API working locally
- ⏳ **In Progress:** Serverless deployment using Docker, AWS ECR, and AWS Lambda.

## 1. Data Preparation
The Telco Customer Churn dataset is downloaded, cleaned, and preprocessed locally. 
- Categorical variables are label-encoded.
- The target variable (`Churn`) is moved to the first column for SageMaker XGBoost compatibility.
- Data is split into train (80%) and test (20%) sets.
- The processed CSVs are uploaded to S3 using `boto3`.

## 2. Model Training
The original architecture was designed to use SageMaker's built-in XGBoost algorithm (`xgboost:1.7-1`) on an `ml.m5.xlarge` instance.

*(Note: The SageMaker training job launch was blocked because AWS currently restricts new accounts from launching training instances (Quota limit: 0). To maintain project momentum, a local fallback was implemented).*

### Local Fallback Training
- **Algorithm:** `GradientBoostingClassifier` (Scikit-learn)
- **Accuracy:** 0.7690
- **AUC:** 0.8144

## 3. Inference API (Local Testing)
An inference API was built using **FastAPI** and tested locally using **Uvicorn**.

![API Testing with Swagger UI](images/image1.png)
*(Screenshot showing a successful POST request to the `/predict` endpoint returning a churn probability).*