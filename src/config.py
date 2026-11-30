from pathlib import Path

# Resolve project root (parent of src/)
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIRECTORY = BASE_DIR / "data" / "files"
CHROMA_DIRECTORY = BASE_DIR / ".chroma_db"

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
