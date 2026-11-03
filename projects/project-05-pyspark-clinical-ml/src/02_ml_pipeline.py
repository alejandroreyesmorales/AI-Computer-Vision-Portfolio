import os
import sys

# --- Configuración para Windows ---
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml import Pipeline

# 1. Iniciar Spark
spark = SparkSession.builder \
    .master("local[*]") \
    .appName("BreastCancerMLPipeline") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Cargar y limpiar datos (igual que en el EDA)
df = spark.read.csv("data/data.csv", header=True, inferSchema=True)
if "_c32" in df.columns:
    df = df.drop("_c32")

# 3. Definir el Pipeline
# Paso A: Convertir 'diagnosis' (texto) a 'label' (número)
indexer = StringIndexer(inputCol="diagnosis", outputCol="label")

# Paso B: Juntar todas las columnas numéricas (excepto id, diagnosis, label) en un vector 'features'
# Buscamos todas las columnas que empiecen con las características (ignoramos id y diagnosis)
feature_cols = [col for col in df.columns if col not in ["id", "diagnosis", "label"]]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

# Paso C: Nuestro modelo (Random Forest)
rf = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=100)

# Encadenar los pasos en un Pipeline
pipeline = Pipeline(stages=[indexer, assembler, rf])

# 4. Dividir los datos en Entrenamiento (80%) y Prueba (20%)
train_data, test_data = df.randomSplit([0.8, 0.2], seed=42)

# 5. Entrenar el modelo
print("\n🚀 Entrenando el modelo Random Forest...")
model = pipeline.fit(train_data)

# 6. Hacer predicciones
predictions = model.transform(test_data)

# 7. Evaluar el modelo usando AUC (Area Under the ROC Curve)
evaluator = BinaryClassificationEvaluator(rawPredictionCol="rawPrediction", labelCol="label", metricName="areaUnderROC")
auc = evaluator.evaluate(predictions)

print(f"\n✅ Modelo entrenado exitosamente.")
print(f"📊 Área Bajo la Curva (AUC): {auc:.4f}")

# Mostrar una muestra de las predicciones (diagnóstico real vs predicción)
print("\n--- Muestra de Predicciones ---")
predictions.select("diagnosis", "label", "prediction", "probability").show(5)

spark.stop()