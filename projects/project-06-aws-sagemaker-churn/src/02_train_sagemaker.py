import boto3
import sagemaker
from sagemaker.estimator import Estimator
from sagemaker import image_uris

# 1. Configuración
BUCKET_NAME = "alejandro-sagemaker-churn-bucket"
REGION = "us-east-1"
ROLE_ARN = "arn:aws:iam::427507758151:role/sagemaker-execution-role"

def train_model():
    print("🤖 Iniciando configuración de SageMaker...")
    
    # Creamos la sesión explícitamente con boto3
    boto_session = boto3.Session(region_name=REGION)
    sagemaker_session = sagemaker.Session(boto_session=boto_session)

    # Obtenemos la imagen oficial de XGBoost
    print("📦 Obteniendo imagen de XGBoost...")
    container = image_uris.retrieve("xgboost", REGION, version="1.7-1")

    # Configuramos el "Entrenador" (Estimator) con Spot Instances
    xgb = Estimator(
        image_uri=container,
        role=ROLE_ARN,
        instance_count=1,
        instance_type="ml.m5.xlarge",  # Cambiado a m5
        output_path=f"s3://{BUCKET_NAME}/output",
        sagemaker_session=sagemaker_session,
        disable_profiler=True,
        debugger_hook_config=False,
        use_spot_instances=True,       # <-- Activamos Spot
        max_wait=3600                  # <-- Tiempo máximo de espera (1 hora)
    )

    # Hiperparámetros de XGBoost
    xgb.set_hyperparameters(
        max_depth=5,
        eta=0.2,
        gamma=4,
        min_child_weight=6,
        subsample=0.8,
        objective="binary:logistic",
        num_round=100
    )

    # Definimos la entrada de datos desde S3
    train_input = sagemaker.inputs.TrainingInput(
        s3_data=f"s3://{BUCKET_NAME}/train/train.csv",
        content_type="csv"
    )

    # ¡A entrenar!
    print("🚀 Lanzando el trabajo de entrenamiento con Spot Instances...")
    print("Esto puede tardar unos 5-10 minutos...")
    xgb.fit({"train": train_input})

    print(f"✅ Entrenamiento finalizado.")
    print(f"📁 El modelo se guardó en: {xgb.model_data}")

if __name__ == "__main__":
    train_model()