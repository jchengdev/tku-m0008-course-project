from pathlib import Path

# Resolve project root (parent of src/)
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIRECTORY = BASE_DIR / "data" / "files"
CHROMA_DIRECTORY = BASE_DIR / ".chroma_db"

PAGE_TITLE = "Taiwan International Student Healthcare & Admin Explainer"
PAGE_ICON = "🏥"
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
