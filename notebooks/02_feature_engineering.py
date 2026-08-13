# Databricks notebook source

print("=" * 60)
print("Starting Feature Engineering")
print("=" * 60)

from pyspark.sql.functions import * 

dbutils.widgets.text("catalog","ahu_catalog")
dbutils.widgets.text("schema","analytics")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

print("Reading raw_sensor_data table...")
#read raw sensor data
df = spark.read.table(f"{catalog}.{schema}.raw_sensor_data")
#display(df) - datea is visible as we have already catalog we have seen raw_sensor_data

#Feature 1 — Temperature Difference
features_df = df.withColumn("temp_difference", col("outside_temperature") - col("room_temperature"))

#Feature 2 — Humidity Airflow Ratio
features_df = features_df.withColumn(
    "humidity_airflow_ratio", 
    col("humidity")/col("airflow")
    )
#feature 3 - Cooling load indicator
features_df = features_df.withColumn(
    "cooling_load_index", col("temp_difference") * col("humidity")
)

#Display Engineered Features
display(features_df)

print(f"Feature table contains {df.count()} rows")

#Save feature table 
features_df.write.mode("overwrite").saveAsTable("ahu_catalog.analytics.sensor_features")

#save results to locally
features_df.toPandas().to_csv(
    "/Workspace/Users/satyasai5m6@gmail.com/ahu_analytics/results/feature_output.csv",
    index=False
)

print("Feature Engineering Completed Successfully")

