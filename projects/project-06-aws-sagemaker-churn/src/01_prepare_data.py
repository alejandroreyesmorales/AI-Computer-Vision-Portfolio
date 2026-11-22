import pandas as pd
import numpy as np
import boto3
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 1. Configuración
BUCKET_NAME = "alejandro-sagemaker-churn-bucket" 
REGION = "us-east-1"

# Creamos la carpeta 'data' si no existe
DATA_DIR = "data"
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

def download_and_prepare_data():
    print("📥 Descargando dataset de Telco Churn...")
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    df = pd.read_csv(url)

    print("🧹 Limpiando datos...")
    # Limpieza básica
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(inplace=True)
    df.drop(columns=['customerID'], inplace=True)

    # Convertir la etiqueta 'Churn' (Yes/No) a 1/0
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # Codificar variables categóricas
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = le.fit_transform(df[col])

    # Mover 'Churn' a la primera columna (Requisito de SageMaker XGBoost)
    cols = list(df.columns)
    cols.insert(0, cols.pop(cols.index('Churn')))
    df = df[cols]

    # Dividir en Train y Test
    train, test = train_test_split(df, test_size=0.2, random_state=42)

    # Guardar localmente dentro de la carpeta 'data'
    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")
    
    train.to_csv(train_path, header=False, index=False)
    test.to_csv(test_path, header=False, index=False)
    print(f"✅ Datos locales preparados en la carpeta '{DATA_DIR}'")

    return train_path, test_path

def upload_to_s3(train_path, test_path):
    print(f"☁️ Subiendo datos al bucket S3: {BUCKET_NAME}...")
    s3_client = boto3.client('s3', region_name=REGION)

    try:
        s3_client.create_bucket(Bucket=BUCKET_NAME)
        print(f"Bucket {BUCKET_NAME} creado.")
    except s3_client.exceptions.BucketAlreadyOwnedByYou:
        print(f"El bucket {BUCKET_NAME} ya existe.")

    # Subir archivos usando las rutas de la carpeta data
    s3_client.upload_file(train_path, BUCKET_NAME, "train/train.csv")
    s3_client.upload_file(test_path, BUCKET_NAME, "test/test.csv")
    print("✅ Archivos subidos a S3 exitosamente.")

if __name__ == "__main__":
    train_p, test_p = download_and_prepare_data()
    upload_to_s3(train_p, test_p)