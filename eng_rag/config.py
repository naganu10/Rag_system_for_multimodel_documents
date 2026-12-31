"""All paths and tunable settings in one place (no secrets here; see settings.py)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "Volumes" / "eng_rag" / "poc" / "raw_docs"
DATA_DIR = ROOT / "data"

DOCLING_DIR = DATA_DIR / "docling"        # <doc_id>.json, <doc_id>.confidence.json, <doc_id>/ images
VISION_DIR = DATA_DIR / "vision"          # <doc_id>.jsonl  (cached Gemini outputs, keyed by self_ref)
CHUNKS_DIR = DATA_DIR / "chunks"          # <doc_id>.jsonl
EMBED_DIR = DATA_DIR / "embeddings"       # <doc_id>.<model>.parquet
QDRANT_DIR = DATA_DIR / "qdrant"          # local Qdrant backend

# Short names used on the CLI -> file name in RAW_DIR
DOC_ALIASES = {
    "gp435": "nasa_ksc_gp_435_engineering_drawing_practices.pdf",
    "usace": "usace_aec_graphics_standard_2023.pdf",
    "heat": "nasa_19720021024_space_shuttle_heat_transfer_tests_vol1.pdf",
    "meteoroid": "nasa_19730016139_thermal_structural_meteoroid_protection_vol2.pdf",
    "fracture": "nasa_19740027168_fracture_control_shuttle.pdf",
}

# --- Docling ---------------------------------------------------------------
IMAGES_SCALE = 2.0          # scale Docling uses internally for enrichment (picture classifier)
DOCLING_OCR_MODE = "auto"        # auto: OCR only when the PDF has no text layer | on | off
DOCLING_TEXT_LAYER_MIN_CHARS = 200  # chars on the first 5 pages that count as "has a text layer"
DOCLING_TABLE_MODE = "fast"      # fast | accurate  (Gemini corrects complex tables anyway, see routing)
# Docling keeps every page image in RAM when asked to generate images, which blew memory on a
# 96-page document. So Docling generates no images; crops are rendered on demand with PyMuPDF.
CROP_DPI = 144
CROP_PAD_PT = 4             # padding around bboxes when cropping

# --- Routing thresholds ----------------------------------------------------
TABLE_SCORE_MIN = 0.70      # below -> table goes to vision
TABLE_MAX_SPANS = 3         # more spanning cells than this -> vision
TABLE_MAX_HEADER_ROWS = 1   # more header rows than this -> vision
TABLE_EMPTY_CELL_FRAC = 0.30
DRAWING_PAGE_AREA_FRAC = 0.60   # picture covering this share of the page -> drawing
PICTURE_CLASS_MIN_CONF = 0.50
PAGE_PARSE_POOR_GRADE = "poor"
NUMBER_DIFF_FLAG_FRAC = 0.10    # >10% numeric tokens differ docling vs vision -> review_flag

# --- Vision (Gemini) -------------------------------------------------------
VISION_SLEEP_SECONDS = 0.0        # pause after each call (0 on a paid tier; 4.0 kept us under free-tier RPM)
VISION_WORKERS = 8                # parallel Gemini calls per document (paid tier 1 allows ~1000 RPM)
VISION_MAX_RPM = 600              # token bucket shared by the workers; stay under the tier limit
VISION_RETRY_BASE_SECONDS = 2.0   # backoff base on 429 / transient errors (2, 4, 8, 16 s)
ROUTER_MODEL = ""                 # model for router + chat memory; "" = MODEL from .env. Measured: flash-lite is not faster here (~0.8 s either way)
ROUTER_MAX_REWRITES = 1           # query rewrites per question (was 2); fewer searches, same hit rate
SEARCH_WORKERS = 8                # parallel embed + vector-search calls per question
COMPARE_MIN_PER_DOC = 3           # comparison between named documents: guaranteed final slots per document
ROUTER_MIN_K_VISUAL = 2           # visual hits always fetched, even when the router picks text only
PARSE_WORKERS = 1                 # Docling processes in parallel (each ~3-5 GB RAM); 2 is safe on 32 GB
VISION_MAX_RETRIES = 4
VISION_MAX_OUTPUT_TOKENS = 8192

# --- Chunking --------------------------------------------------------------
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 30
MAX_TABLE_CHARS = 3000

# --- Embeddings (Voyage) ---------------------------------------------------
TEXT_EMBED_MODEL = "voyage-3.5"
VISUAL_EMBED_MODEL = "voyage-multimodal-3"
EMBED_DIM = 1024
TEXT_EMBED_BATCH = 64
VISUAL_EMBED_BATCH = 8

# --- Databricks ------------------------------------------------------------
CATALOG = "eng_rag"
SCHEMA = "poc"
ARTIFACTS_VOLUME = "artifacts"
STAGING_VOLUME = "staging"
TEXT_TABLE = f"{CATALOG}.{SCHEMA}.gold_chunks_text"
VISUAL_TABLE = f"{CATALOG}.{SCHEMA}.gold_chunks_visual"
UNION_VIEW = f"{CATALOG}.{SCHEMA}.gold_chunks"
TEXT_INDEX = f"{CATALOG}.{SCHEMA}.gold_chunks_text_idx"
VISUAL_INDEX = f"{CATALOG}.{SCHEMA}.gold_chunks_visual_idx"

for _d in (DATA_DIR, DOCLING_DIR, VISION_DIR, CHUNKS_DIR, EMBED_DIR):
    _d.mkdir(parents=True, exist_ok=True)
