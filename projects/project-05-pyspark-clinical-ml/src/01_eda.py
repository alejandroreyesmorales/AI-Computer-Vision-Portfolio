import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

# --- Configuración para Windows ---
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

from pyspark.sql import SparkSession

# 1. Iniciar Spark
spark = SparkSession.builder \
    .master("local[*]") \
    .appName("BreastCancerEDA") \
    .getOrCreate()

# Reducir los logs de advertencia para que la consola se vea limpia
spark.sparkContext.setLogLevel("ERROR")

# 2. Cargar los datos (Actualizado con tu nombre de archivo)
file_path = "data/data.csv" 
df = spark.read.csv(file_path, header=True, inferSchema=True)

print("\n--- 3. Esquema original ---")
df.printSchema()

# 4. Limpiar la columna basura ('Unnamed: 32') si existe
if "Unnamed: 32" in df.columns:
    df = df.drop("Unnamed: 32")
    print("\n✅ Columna 'Unnamed: 32' eliminada.")

# 5. Distribución de la variable objetivo (diagnosis)
print("\n--- 5. Distribución de clases (Diagnóstico) ---")
class_counts = df.groupBy("diagnosis").count().collect()
for row in class_counts:
    print(f"{row['diagnosis']}: {row['count']} casos")

# 6. Estadísticas descriptivas de algunas características clave
print("\n--- 6. Estadísticas descriptivas (primeras 5 columnas) ---")
# Tomamos las primeras columnas numéricas para no saturar la consola
cols_to_describe = df.columns[2:7] 
df.select(cols_to_describe).describe().show()

# 7. Generar una gráfica simple con Pandas/Seaborn
# Como el dataset es pequeño, lo pasamos a Pandas SOLO para graficar
pandas_df = df.select("diagnosis").toPandas()

plt.figure(figsize=(6,4))
sns.countplot(data=pandas_df, x="diagnosis", hue="diagnosis", palette="Set2", legend=False)
plt.title("Distribución de Diagnósticos (Benigno vs Maligno)")
plt.xlabel("Diagnóstico")
plt.ylabel("Cantidad de Pacientes")

# Guardar la imagen en la nueva carpeta images/
plt.savefig("images/diagnosis_distribution.png", dpi=300, bbox_inches='tight')
print("\n✅ Gráfica guardada como 'images/diagnosis_distribution.png'")

# Detener Spark
spark.stop()