# AWS SageMaker Telco Churn Prediction

End-to-end Machine Learning pipeline designed for AWS SageMaker and S3, with a local fallback for training due to AWS Service Quota limitations on new accounts.

## Project Status
- ✅ Data preparation and preprocessing (Pandas, Scikit-learn)
- ✅ Upload to AWS S3 bucket (`alejandro-sagemaker-churn-bucket`)
- ✅ SageMaker XGBoost training script ready
- ✅ Local fallback training (Gradient Boosting) 
- ✅ FastAPI inference API working locally
- ✅ Docker containerization and local Lambda simulation testing
- ⏳ **In Progress:** Deployment to AWS ECR and AWS Lambda.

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

## 4. Docker Containerization & Local Lambda Simulation
The FastAPI application was containerized using Docker, following the official AWS Lambda Python 3.9 base image. 

To test the container locally without deploying to AWS, we simulated an AWS API Gateway event. This required passing a properly formatted JSON payload to the Lambda Runtime Interface Emulator. 

**Step 1: Create the event payload (`event.json`)**

```bash
cat > event.json << 'EOF'
{
  "resource": "/{proxy+}",
  "path": "/predict",
  "httpMethod": "POST",
  "headers": {"Content-Type": "application/json"},
  "multiValueHeaders": {"Content-Type": ["application/json"]},
  "queryStringParameters": null,
  "multiValueQueryStringParameters": null,
  "pathParameters": {"proxy": "predict"},
  "stageVariables": null,
  "requestContext": {
    "resourcePath": "/{proxy+}",
    "httpMethod": "POST",
    "path": "/predict",
    "stage": "prod",
    "identity": {"sourceIp": "127.0.0.1"}
  },
  "body": "{\"features\": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18]}",
  "isBase64Encoded": false
}
EOF
```

**Step 2: Invoke the container using the event file**

```bash
curl -s -XPOST "http://localhost:9000/2015-03-31/functions/function/invocations" -d @event.json
```

![Docker container response](images/image2.png)
*(Screenshot showing the Docker container responding with a 200 status code and the churn prediction).*