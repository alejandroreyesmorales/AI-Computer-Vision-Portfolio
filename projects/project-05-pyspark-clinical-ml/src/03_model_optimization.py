import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- Configuración para Windows ---
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml import Pipeline
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

# 1. Iniciar Spark
spark = SparkSession.builder \
    .master("local[*]") \
    .appName("BreastCancerOptimization") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Cargar datos
df = spark.read.csv("data/data.csv", header=True, inferSchema=True)
if "_c32" in df.columns:
    df = df.drop("_c32")

# 3. Preprocesamiento
indexer = StringIndexer(inputCol="diagnosis", outputCol="label")
feature_cols = [col for col in df.columns if col not in ["id", "diagnosis", "label"]]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

# Separar Train / Test
train_data, test_data = df.randomSplit([0.8, 0.2], seed=42)

# --- PARTE 1: OPTIMIZACIÓN CON CROSSVALIDATOR ---
print("\n🔍 Iniciando búsqueda de hiperparámetros (esto puede tardar unos minutos)...")

rf = RandomForestClassifier(labelCol="label", featuresCol="features", seed=42)

# Creamos el Pipeline (sin el modelo, lo agregaremos en la rejilla)
pipeline = Pipeline(stages=[indexer, assembler, rf])

# Definir la rejilla de hiperparámetros
paramGrid = ParamGridBuilder() \
    .addGrid(rf.numTrees, [50, 100]) \
    .addGrid(rf.maxDepth, [5, 10]) \
    .build()

# Evaluador
evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")

# Configurar CrossValidator (usaremos 3 folds para no hacerlo tan lento en local)
crossval = CrossValidator(estimator=pipeline,
                          estimatorParamMaps=paramGrid,
                          evaluator=evaluator,
                          numFolds=3)

# Entrenar
cvModel = crossval.fit(train_data)

# Extraer el mejor modelo
best_model = cvModel.bestModel

# Hacer predicciones con el mejor modelo
predictions = best_model.transform(test_data)

# Evaluar el mejor modelo
auc_best = evaluator.evaluate(predictions)

# Calcular Accuracy (Tasa de aciertos)
acc_evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
accuracy_best = acc_evaluator.evaluate(predictions)

print("\n🏆 --- RESULTADOS DEL MEJOR MODELO ---")
print(f"Área Bajo la Curva (AUC): {auc_best:.4f}")
print(f"Accuracy (Tasa de aciertos): {accuracy_best:.4f}")

# --- PARTE 2: FEATURE IMPORTANCE (IMPORTANCIA DE CARACTERÍSTICAS) ---
print("\n🌟 --- IMPORTANCIA DE LAS CARACTERÍSTICAS ---")

# El mejor modelo tiene 3 etapas: [StringIndexer, VectorAssembler, RandomForest]
# Extraemos el modelo de RandomForest (la última etapa)
rf_model = best_model.stages[-1]

# Obtener los valores de importancia
importances = rf_model.featureImportances.toArray()

# Crear un DataFrame de Pandas para graficar fácilmente
feature_importance_df = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": importances
})

# Ordenar de mayor a menor y tomar el Top 10
top_features = feature_importance_df.sort_values(by="Importance", ascending=False).head(10)

# Imprimir en consola
print(top_features.to_string(index=False))

# Graficar
plt.figure(figsize=(10, 6))
sns.barplot(data=top_features, x="Importance", y="Feature", palette="viridis")
plt.title("Top 10 Características más Importantes para el Modelo")
plt.xlabel("Importancia Relativa")
plt.ylabel("Característica")
plt.tight_layout()
plt.savefig("images/feature_importance.png", dpi=300)
print("\n✅ Gráfica guardada como 'images/feature_importance.png'")

spark.stop()