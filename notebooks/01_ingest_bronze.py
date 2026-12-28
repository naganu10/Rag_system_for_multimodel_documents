# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Ingest raw PDFs into the bronze table
# MAGIC One row per file in `/Volumes/<catalog>/<schema>/raw_docs`.
# MAGIC Attach **Serverless** compute (not the SQL warehouse) before running.

# COMMAND ----------

dbutils.widgets.text("catalog", "eng_rag")
dbutils.widgets.text("schema", "poc")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
RAW_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/raw_docs/"
BRONZE_TABLE = f"{CATALOG}.{SCHEMA}.bronze_documents"

# COMMAND ----------

display(dbutils.fs.ls(RAW_PATH))

# COMMAND ----------

from pyspark.sql import functions as F

bronze = (
    spark.read.format("binaryFile")
    .option("pathGlobFilter", "*.pdf")
    .load(RAW_PATH)
    .select(
        F.regexp_replace("path", "^dbfs:", "").alias("path"),
        F.element_at(F.split("path", "/"), -1).alias("file_name"),
        F.col("length").alias("size_bytes"),
        F.sha2(F.col("content"), 256).alias("file_hash"),
        F.current_timestamp().alias("ingested_at"),
    )
)
bronze.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(BRONZE_TABLE)

# COMMAND ----------

display(spark.table(BRONZE_TABLE))
