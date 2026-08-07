# Databricks notebook source

dbutils.widgets.text("catalog","ahu_catalog")
dbutils.widgets.text("schema","analytics")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

df = spark.read.csv(
    #f"{catalog}.{schema}.ahu_sensor_data"
    "file:/Workspace/Users/satyasai5m6@gmail.com/2026_MLProjects/data/sample_data/ahu_sensor_data.csv",
    header=True,
    inferSchema=True
)
df.write.mode("overwrite").saveAsTable(
    f"{catalog}.{schema}.raw_sensor_data"
    #"ahu_catalog.analytics.raw_sensor_data"
)