# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Chunk silver elements into the gold table
# MAGIC - Text: recursive chunking per page (`recursive_<size>_<overlap>`).
# MAGIC - Tables: one chunk per table; very large tables are split by rows with the header repeated (`table_aware`).
# MAGIC
# MAGIC `page_image` elements are not chunked here; they wait for the OCR / vision step.

# COMMAND ----------

# MAGIC %pip install langchain-text-splitters --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "eng_rag")
dbutils.widgets.text("schema", "poc")
dbutils.widgets.text("chunk_size", "1000")
dbutils.widgets.text("chunk_overlap", "150")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
CHUNK_SIZE = int(dbutils.widgets.get("chunk_size"))
CHUNK_OVERLAP = int(dbutils.widgets.get("chunk_overlap"))
SILVER_TABLE = f"{CATALOG}.{SCHEMA}.silver_elements"
GOLD_TABLE = f"{CATALOG}.{SCHEMA}.gold_chunks"

# COMMAND ----------

# FUNCTIONS (no Spark needed, so this cell can be tested outside Databricks)
import hashlib
from collections import defaultdict

from langchain_text_splitters import RecursiveCharacterTextSplitter

MIN_CHUNK_CHARS = 30
MAX_TABLE_CHARS = 3000


def split_table(markdown, max_chars=MAX_TABLE_CHARS):
    """Keep a table whole if it fits; otherwise split by rows, repeating the header."""
    if len(markdown) <= max_chars:
        return [markdown]
    lines = markdown.split("\n")
    header, rows = lines[:2], lines[2:]
    header_len = sum(len(h) + 1 for h in header)
    parts, current, size = [], [], header_len
    for row in rows:
        if current and size + len(row) + 1 > max_chars:
            parts.append("\n".join(header + current))
            current, size = [], header_len
        current.append(row)
        size += len(row) + 1
    if current:
        parts.append("\n".join(header + current))
    return parts


def build_chunks(elements, chunk_size=1000, chunk_overlap=150):
    """elements: dicts with doc_path, file_name, page_number, element_index, element_type, content."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    text_strategy = f"recursive_{chunk_size}_{chunk_overlap}"
    pages = defaultdict(list)
    for e in elements:
        if e["element_type"] in ("text", "table") and e["content"]:
            pages[(e["doc_path"], e["file_name"], e["page_number"])].append(e)

    chunks = []
    for (doc_path, file_name, page_number), items in sorted(pages.items()):
        items.sort(key=lambda e: e["element_index"])
        pieces = []
        page_text = "\n\n".join(e["content"] for e in items if e["element_type"] == "text")
        pieces += [("text", text_strategy, t) for t in splitter.split_text(page_text)]
        for e in items:
            if e["element_type"] == "table":
                pieces += [("table", "table_aware", t) for t in split_table(e["content"])]

        for i, (chunk_type, strategy, text) in enumerate(pieces):
            if len(text.strip()) < MIN_CHUNK_CHARS:
                continue
            key = f"{doc_path}|{page_number}|{strategy}|{i}"
            chunks.append({
                "chunk_id": hashlib.sha256(key.encode()).hexdigest()[:32],
                "doc_path": doc_path,
                "file_name": file_name,
                "page_number": page_number,
                "chunk_index": i,
                "chunk_type": chunk_type,
                "strategy": strategy,
                "text": text,
                "char_count": len(text),
            })
    return chunks

# COMMAND ----------

from pyspark.sql.types import IntegerType, StringType, StructField, StructType

schema = StructType([
    StructField("chunk_id", StringType(), False),
    StructField("doc_path", StringType()),
    StructField("file_name", StringType()),
    StructField("page_number", IntegerType()),
    StructField("chunk_index", IntegerType()),
    StructField("chunk_type", StringType()),
    StructField("strategy", StringType()),
    StructField("text", StringType()),
    StructField("char_count", IntegerType()),
])

elements = [r.asDict() for r in spark.table(SILVER_TABLE).where("element_type IN ('text', 'table')").collect()]
chunks = build_chunks(elements, CHUNK_SIZE, CHUNK_OVERLAP)
print(f"{len(elements)} elements -> {len(chunks)} chunks")

(spark.createDataFrame(chunks, schema)
    .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(GOLD_TABLE))

# Needed later so a vector search index can stay in sync with this table
spark.sql(f"ALTER TABLE {GOLD_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

# COMMAND ----------

display(
    spark.table(GOLD_TABLE)
    .groupBy("file_name", "chunk_type", "strategy")
    .count()
    .orderBy("file_name", "chunk_type")
)

# COMMAND ----------

display(spark.table(GOLD_TABLE).orderBy("file_name", "page_number", "chunk_index").limit(20))
