from pathlib import Path

# Resolve project root (parent of src/)
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIRECTORY = BASE_DIR / "data" / "files"
QDRANT_URL = (
    "https://fd3bcbe8-4444-406f-be6d-050db89a5e43.ap-northeast-2-0.aws.cloud.qdrant.io"
)
QDRANT_COLLECTION = "tku_admin_pdf_gemini_embedding_001_v1"
EMBEDDING_DIMENSIONS = 3072
BGE_COLLECTION = "tku_admin_scraped_bge_m3_v1"
BGE_EMBEDDING_MODEL = "BAAI/bge-m3"
BGE_EMBEDDING_DIMENSIONS = 1024
BGE_EMBEDDING_BACKEND_SETTING = "BGE_EMBEDDING_BACKEND"
BGE_EMBEDDING_ENDPOINT_SETTING = "BGE_EMBEDDING_ENDPOINT_URL"
BGE_EMBEDDING_API_KEY_SETTING = "BGE_EMBEDDING_API_KEY"

PAGE_TITLE = "Taiwan International Student Healthcare & Admin Explainer"
PAGE_ICON = "🏥"
EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"
CHAT_MODELS = (
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    DEFAULT_CHAT_MODEL,
    "gemini-3.1-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
)
