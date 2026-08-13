# Databricks notebook source

print("=" * 60)
print("Starting Model Training")
print("=" * 60)

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

dbutils.widgets.text("catalog","ahu_catalog")
dbutils.widgets.text("schema","analytics")
dbutils.widgets.text("experiment_path", "/Shared/ahu_ml_experiment")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
experiment_path = dbutils.widgets.get("experiment_path")
mlflow.set_experiment(experiment_path)

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

print("Loading feature table...")
df = spark.read.table(
    f"{catalog}.{schema}.sensor_features"
)

pdf = df.toPandas()

feature_columns = [
    "room_temperature",
    "outside_temperature",
    "humidity",
    "airflow",
    "temp_difference",
    "humidity_airflow_ratio",
    "cooling_load_index"
]

X = pdf[feature_columns]
y = pdf["energy_usage"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Random Forest model...")

with mlflow.start_run():

    model = RandomForestRegressor(
        n_estimators=50,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    #infer signature addition
    signature = infer_signature(X_train,model.predict(X_train))

    rmse = mean_squared_error(
        y_test,
        predictions
    ) ** 0.5

    print("RMSE:", rmse)
    print(f"RMSE : {rmse:.4f}")

    mlflow.log_metric("rmse", rmse)

    mlflow.log_param(
        "n_estimators",
        50
    )

    mlflow.sklearn.log_model(
    model,
    artifact_path="ahu_energy_model",
    signature = signature,
    registered_model_name=f"{catalog}.{schema}.ahu_energy_forecast_model"
    )
    
    print("Saving model to MLflow...")
    print("Training Completed Successfully")
