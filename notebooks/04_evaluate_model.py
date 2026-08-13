# Databricks notebook source

print("=" * 60)
print("Evaluating Model")
print("=" * 60)

dbutils.widgets.text("catalog","ahu_catalog")
dbutils.widgets.text("schema","analytics")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")


# read feature table 
df = spark.read.table(f"{catalog}.{schema}.sensor_features")
pdf = df.toPandas()
import pandas as pd
#build train test
from sklearn.model_selection import train_test_split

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

#Train model
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=50,
    random_state=42
)

model.fit(X_train, y_train)

# Generate predictions
predictions = model.predict(X_test)

# Calculate predictions
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

rmse = mean_squared_error(
    y_test,
    predictions
) ** 0.5

mae = mean_absolute_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)

print(f"RMSE : {rmse}")
print(f"MAE : {mae}")
print("R2  : {r2}")

#Feature importance
importance_df = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

display(importance_df)

#Save evaluation results
results_df = pd.DataFrame({
    "actual": y_test,
    "predicted": predictions
})

results_df.head()

results_df.to_csv(
    "/tmp/predictions.csv",
    index=False
)

#Create evaluation table 
results_spark = spark.createDataFrame(
    results_df
)

results_spark.write.mode(
    "overwrite"
).saveAsTable(
    f"{catalog}.{schema}.predictions"
)
print("Evaluation Completed Successfully")