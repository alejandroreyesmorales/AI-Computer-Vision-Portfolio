import os
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# --- Configuración de rutas ---
DATA_DIR = "data"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.joblib")

def load_data():
    """Carga los datos de entrenamiento y prueba desde los archivos CSV."""
    print("📥 Cargando datos...")
    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")
    
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"No se encontró {train_path}. Ejecuta 01_prepare_data.py primero.")
        
    train = pd.read_csv(train_path, header=None)
    test = pd.read_csv(test_path, header=None)
    
    X_train = train.iloc[:, 1:]
    y_train = train.iloc[:, 0]
    X_test = test.iloc[:, 1:]
    y_test = test.iloc[:, 0]
    
    print(f"✅ Datos cargados: {X_train.shape[0]} muestras de entrenamiento, {X_test.shape[0]} de prueba.")
    return X_train, y_train, X_test, y_test

def train_model(X_train, y_train):
    """Entrena el modelo Gradient Boosting de Scikit-learn."""
    print("🤖 Entrenando modelo Gradient Boosting (Scikit-learn)...")
    
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.2,
        max_depth=5,
        subsample=0.8,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    print("✅ Entrenamiento finalizado.")
    return model

def evaluate_and_save(model, X_test, y_test):
    """Evalúa el modelo, imprime métricas y guarda el archivo .joblib en /models."""
    print("\n📊 Evaluando el modelo...")
    
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    
    print(f"Accuracy (Exactitud): {acc:.4f}")
    print(f"AUC (Área bajo la curva): {auc:.4f}")
    print("\n--- Reporte de Clasificación ---")
    print(classification_report(y_test, preds))
    
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        print(f"📁 Carpeta '{MODEL_DIR}' creada.")
        
    joblib.dump(model, MODEL_PATH)
    print(f"\n💾 Modelo guardado exitosamente en: {MODEL_PATH}")

if __name__ == "__main__":
    print("--- INICIANDO ENTRENAMIENTO LOCAL (FALLBACK) ---")
    X_train, y_train, X_test, y_test = load_data()
    trained_model = train_model(X_train, y_train)
    evaluate_and_save(trained_model, X_test, y_test)
    print("\n🎉 Proceso completado. Listo para la fase de Dockerización.")