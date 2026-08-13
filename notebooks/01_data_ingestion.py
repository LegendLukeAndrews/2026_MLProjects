# Databricks notebook source

print("="*60)
print("Starting Data Ingestion")
print("="*60)

try:
    dbutils.widgets.text("catalog","ahu_catalog")
    dbutils.widgets.text("schema","analytics")
    
    catalog = dbutils.widgets.get("catalog")
    schema = dbutils.widgets.get("schema")

    print("Catalog: {catalog}")
    print(f"Schema: {schema}")

    print("\nReading AHU sensor dataset...")
    df = spark.read.csv(
        "file:/Workspace/Users/satyasai5m6@gmail.com/2026_MLProjects/data/sample_data/ahu_sensor_data.csv",
        header=True,
        inferSchema=True
        )
    rows = df.count()
    print(f"Successfully loaded {rows} records")

    print("Writing Delta table")
    df.write.mode("overwrite").saveAsTable(f"{catalog}.{schema}.raw_sensor_data")

    print("Table created successfully")
    print("Data Ingestion Completed successfully")
except Exception as e:
    print(f"Error:{e}")

    raise
