"""Databricks backend: Delta tables (source of truth) + Vector Search hybrid indexes.

Push path (no Spark needed locally):
  1. upload image crops to /Volumes/<catalog>/<schema>/artifacts/<doc_id>/
  2. write chunks+vectors to parquet, upload to /Volumes/<catalog>/<schema>/staging/
  3. CREATE OR REPLACE TABLE ... AS SELECT * FROM parquet.`...`  via SQL warehouse
  4. Vector Search: endpoint + one Delta Sync index per modality (self-managed embeddings), TRIGGERED sync
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from eng_rag import config
from eng_rag.settings import get_settings
from eng_rag.store.base import VectorStore, modality_of

TABLE_OF = {"text": config.TEXT_TABLE, "visual": config.VISUAL_TABLE}
INDEX_OF = {"text": config.TEXT_INDEX, "visual": config.VISUAL_INDEX}

# Columns returned by hybrid_search (Vector Search caps the payload, so no embed_text/content twice)
SEARCH_COLUMNS = ["chunk_id", "doc_id", "file_name", "chunk_type", "source", "page_start", "page_end",
                  "heading_path_str", "section_number", "content", "image_path", "drawing_number", "review_flag"]

ARROW_SCHEMA = pa.schema([
    ("chunk_id", pa.string()), ("doc_id", pa.string()), ("file_name", pa.string()), ("doc_title", pa.string()),
    ("chunk_type", pa.string()), ("source", pa.string()), ("review_flag", pa.bool_()),
    ("page_start", pa.int32()), ("page_end", pa.int32()), ("bboxes", pa.string()),
    ("element_refs", pa.list_(pa.string())),
    ("heading_path", pa.list_(pa.string())), ("heading_path_str", pa.string()), ("section_number", pa.string()),
    ("content", pa.string()), ("embed_text", pa.string()), ("keywords", pa.list_(pa.string())),
    ("image_path", pa.string()),
    ("table_index", pa.int32()), ("row_range", pa.string()), ("n_rows", pa.int32()), ("n_cols", pa.int32()),
    ("has_spans", pa.bool_()),
    ("picture_class", pa.string()), ("class_confidence", pa.float32()), ("drawing_number", pa.string()),
    ("revision", pa.string()), ("standards", pa.list_(pa.string())),
    ("embedding_model", pa.string()), ("char_count", pa.int32()), ("created_at", pa.string()),
    ("embedding", pa.list_(pa.float32())),
])


class DatabricksStore(VectorStore):
    def __init__(self):
        from databricks.sdk import WorkspaceClient

        s = get_settings()
        if not s.databricks_ready:
            raise RuntimeError("DATABRICKS_HOST, DATABRICKS_TOKEN and DATABRICKS_WAREHOUSE_ID must be set in .env")
        self.s = s
        self.host = s.databricks_host.rstrip("/")
        self.w = WorkspaceClient(host=self.host, token=s.databricks_token)
        self._vsc = None

    # ---- SQL ---------------------------------------------------------------
    def sql(self, statement: str, fetch: bool = False):
        from databricks import sql as dbsql

        host = self.host.replace("https://", "").replace("http://", "")
        with dbsql.connect(server_hostname=host, http_path=f"/sql/1.0/warehouses/{self.s.databricks_warehouse_id}",
                           access_token=self.s.databricks_token) as conn:
            with conn.cursor() as cur:
                cur.execute(statement)
                if fetch:
                    cols = [d[0] for d in cur.description]
                    return [dict(zip(cols, r)) for r in cur.fetchall()]
        return None

    def ensure_schema(self):
        self.sql(f"CREATE CATALOG IF NOT EXISTS {config.CATALOG}")
        self.sql(f"CREATE SCHEMA IF NOT EXISTS {config.CATALOG}.{config.SCHEMA}")
        for vol in (config.ARTIFACTS_VOLUME, config.STAGING_VOLUME):
            self.sql(f"CREATE VOLUME IF NOT EXISTS {config.CATALOG}.{config.SCHEMA}.{vol}")

    # ---- Files -------------------------------------------------------------
    def _vol(self, volume: str, *parts: str) -> str:
        return "/".join([f"/Volumes/{config.CATALOG}/{config.SCHEMA}/{volume}", *parts])

    def upload_bytes(self, data: bytes, target: str):
        self.w.files.upload(target, io.BytesIO(data), overwrite=True)

    def upload_source_pdfs(self, pdfs: list[Path]):
        """Keep a copy of every source PDF in the raw_docs volume (skips files already there)."""
        self.ensure_schema()
        self.sql(f"CREATE VOLUME IF NOT EXISTS {config.CATALOG}.{config.SCHEMA}.raw_docs")
        existing = set()
        try:
            existing = {e.name for e in self.w.files.list_directory_contents(self._vol("raw_docs"))}
        except Exception:
            pass
        n = 0
        for pdf in pdfs:
            if pdf.name in existing:
                continue
            self.upload_bytes(pdf.read_bytes(), self._vol("raw_docs", pdf.name))
            n += 1
        print(f"[databricks] uploaded {n} source PDFs to raw_docs volume ({len(existing)} already there)")

    def upload_images(self, chunks: list[dict]) -> dict[str, str]:
        """Upload every local image_path once; return local->volume path map."""
        mapping: dict[str, str] = {}
        existing: dict[str, set[str]] = {}   # doc_id -> file names already in the volume (one listing per doc)
        uploaded = skipped = 0
        for c in chunks:
            p = c.get("image_path")
            if not p or p in mapping or p.startswith("/Volumes/"):
                continue
            local = Path(p)
            if not local.exists():
                continue
            doc_id = c["doc_id"]
            if doc_id not in existing:
                try:
                    existing[doc_id] = {e.name for e in self.w.files.list_directory_contents(
                        self._vol(config.ARTIFACTS_VOLUME, doc_id))}
                except Exception:
                    existing[doc_id] = set()
            target = self._vol(config.ARTIFACTS_VOLUME, doc_id, local.name)
            if local.name in existing[doc_id]:
                skipped += 1
            else:
                self.upload_bytes(local.read_bytes(), target)
                uploaded += 1
            mapping[p] = target
        print(f"[databricks] images: {uploaded} uploaded, {skipped} already in volume")
        return mapping

    # ---- Tables ------------------------------------------------------------
    def upsert(self, chunks: list[dict], vectors: dict[str, list[float]]) -> dict:
        self.ensure_schema()
        img_map = self.upload_images(chunks)
        rows = {"text": [], "visual": []}
        missing = 0
        for c in chunks:
            vec = vectors.get(c["chunk_id"])
            if vec is None:
                missing += 1
                continue
            r = {k: c.get(k) for k in [f.name for f in ARROW_SCHEMA] if k != "embedding"}
            r["image_path"] = img_map.get(c.get("image_path"), c.get("image_path"))
            r["embedding"] = vec
            rows[modality_of(c)].append(r)

        counts = {"missing_vector": missing}
        for mod, rs in rows.items():
            table = TABLE_OF[mod]
            if not rs:
                counts[mod] = 0
                continue
            buf = io.BytesIO()
            pq.write_table(pa.Table.from_pylist(rs, schema=ARROW_SCHEMA), buf)
            staged = self._vol(config.STAGING_VOLUME, f"{table.split('.')[-1]}.parquet")
            self.upload_bytes(buf.getvalue(), staged)
            self.sql(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM parquet.`{staged}`")
            self.sql(f"ALTER TABLE {table} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
            counts[mod] = len(rs)
            print(f"[databricks] {table}: {len(rs)} rows")

        non_vec = ", ".join(f.name for f in ARROW_SCHEMA if f.name != "embedding")
        self.sql(f"CREATE OR REPLACE VIEW {config.UNION_VIEW} AS "
                 f"SELECT {non_vec} FROM {config.TEXT_TABLE} UNION ALL SELECT {non_vec} FROM {config.VISUAL_TABLE}")
        return counts

    # ---- Vector Search -----------------------------------------------------
    @property
    def vsc(self):
        if self._vsc is None:
            from databricks.vector_search.client import VectorSearchClient

            self._vsc = VectorSearchClient(workspace_url=self.host, personal_access_token=self.s.databricks_token,
                                           disable_notice=True)
        return self._vsc

    def _ensure_endpoint(self):
        name = self.s.vs_endpoint
        try:
            self.vsc.get_endpoint(name)
        except Exception:
            print(f"[databricks] creating Vector Search endpoint {name} ...")
            self.vsc.create_endpoint(name=name, endpoint_type="STANDARD")
        self.vsc.wait_for_endpoint(name, verbose=False) if hasattr(self.vsc, "wait_for_endpoint") else None

    def _index(self, modality: str):
        try:
            return self.vsc.get_index(endpoint_name=self.s.vs_endpoint, index_name=INDEX_OF[modality])
        except Exception:
            return None

    def ensure_index(self) -> dict:
        self._ensure_endpoint()
        status = {}
        for mod in ("text", "visual"):
            idx = self._index(mod)
            if idx is None:
                print(f"[databricks] creating index {INDEX_OF[mod]} ...")
                idx = self.vsc.create_delta_sync_index(
                    endpoint_name=self.s.vs_endpoint,
                    index_name=INDEX_OF[mod],
                    source_table_name=TABLE_OF[mod],
                    pipeline_type="TRIGGERED",
                    primary_key="chunk_id",
                    embedding_dimension=config.EMBED_DIM,
                    embedding_vector_column="embedding",
                    columns_to_sync=[f.name for f in ARROW_SCHEMA if f.name != "embedding"],
                )
            else:
                try:
                    idx.sync()
                except Exception as e:
                    print(f"[databricks] sync {INDEX_OF[mod]}: {str(e)[:120]}")
            expected = None
            try:
                expected = int(list(self.sql(f"SELECT COUNT(*) AS n FROM {TABLE_OF[mod]}", fetch=True)[0].values())[0])
            except Exception as e:
                print(f"[databricks] count {TABLE_OF[mod]}: {str(e)[:120]}")
            status[mod] = self._wait_ready(idx, INDEX_OF[mod], expected_rows=expected)
        return status

    def _wait_ready(self, idx, name: str, timeout: int = 1800, expected_rows: int | None = None) -> dict:
        """Wait until the index is ONLINE with no pending update and (if known) holds every source row.
        An online index reports ready=True even while a triggered sync is still running."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            d = idx.describe()
            st = d.get("status", {})
            ready = st.get("ready", False)
            state = str(st.get("detailed_state", ""))
            msg = st.get("message", state)
            rows = st.get("indexed_row_count")
            syncing = any(k in state.upper() for k in ("TRIGGERED_UPDATE", "PENDING", "PROVISIONING"))
            complete = expected_rows is None or (rows is not None and int(rows) >= expected_rows)
            if ready and not syncing and complete:
                return {"status": "ready", "detail": msg, "indexed_rows": rows, "source_rows": expected_rows}
            if ready and not syncing and not complete:
                # sync finished but counts differ: trigger once more, then keep waiting
                print(f"[databricks] {name}: indexed {rows} < source {expected_rows}, re-triggering sync")
                try:
                    idx.sync()
                except Exception as e:
                    print(f"[databricks] sync: {str(e)[:120]}")
                time.sleep(30)
                continue
            msg = f"{state} indexed={rows} source={expected_rows}"
            if "FAILED" in str(msg).upper():
                return {"status": "failed", "detail": msg}
            print(f"[databricks] {name}: {msg} ... waiting")
            time.sleep(30)
        return {"status": "timeout"}

    def hybrid_search(self, query, query_vector, modality="text", k=10, filters=None):
        idx = self._index(modality)
        if idx is None:
            return []
        res = idx.similarity_search(
            query_text=query, query_vector=query_vector, columns=SEARCH_COLUMNS,
            num_results=k, query_type="HYBRID", filters=filters or None, disable_notice=True,
        )
        cols = [c["name"] for c in res.get("manifest", {}).get("columns", [])]
        out = []
        for row in (res.get("result") or {}).get("data_array") or []:   # empty when a filter matches nothing
            d = dict(zip(cols, row))
            d["score"] = d.pop("score", row[-1])
            for k in ("page_start", "page_end", "n_rows", "n_cols", "table_index"):
                if isinstance(d.get(k), float):
                    d[k] = int(d[k])
            out.append(d)
        return out
