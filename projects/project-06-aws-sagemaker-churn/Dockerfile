# 1. Imagen base oficial de AWS Lambda para Python 3.9
FROM public.ecr.aws/lambda/python:3.9

# 2. Copiamos el archivo de requerimientos ligeros
COPY requirements-api.txt ${LAMBDA_TASK_ROOT}

# 3. Instalamos las dependencias
RUN pip install --no-cache-dir -r requirements-api.txt

# 4. Copiamos el código de la API y el modelo
COPY src/app.py ${LAMBDA_TASK_ROOT}
COPY models/churn_model.joblib ${LAMBDA_TASK_ROOT}/models/

# 5. Definimos la variable de entorno para la ruta del modelo en Lambda
ENV MODEL_PATH="/var/task/models/churn_model.joblib"

# 6. Comando que ejecutará AWS Lambda
CMD [ "app.handler" ]