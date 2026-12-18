"""Fill RAG_Chunks (Debug) in the evaluation workbook by re-running the app's retrieval.

Run from the repo root (reads .streamlit/secrets.toml like the app does):

    uv run python tests/user_flow/fill_chunks.py \
        --input tests/user_flow/RAG_Evaluation_Suite.xlsx \
        --output tests/user_flow/chunks.xlsx

Only retrieval is repeated (embed the question, top-4 Qdrant search, same
formatting as the app's prompt context); Gemini is not called and RAG_Answer is
untouched. The original timing lines in the cell are kept below the chunks.
"""

import argparse
import sys
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.auth import resolve_bge_embedding_config, resolve_qdrant_cloud_credentials  # noqa: E402
from src.config import BGE_COLLECTION  # noqa: E402
from src.rag import _format_docs  # noqa: E402
from src.retrieval.bge import get_bge_resources  # noqa: E402

SHEET = "50_QA_Eval"
TOP_K = 4  # matches RAGSystem.answer_question
MAX_CELL = 32767
TIMING_MARK = "\n\n[timing]\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--collection", default=BGE_COLLECTION)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    credentials = resolve_qdrant_cloud_credentials()
    if credentials is None:
        raise SystemExit("QDRANT_API_KEY is not set.")
    embeddings, store = get_bge_resources(
        credentials, resolve_bge_embedding_config(), args.collection
    )

    wb = load_workbook(args.input)
    ws = wb[SHEET]
    headers = {c.value: c.column for c in ws[1]}
    q_col, h_col = headers["Question"], headers["RAG_Chunks (Debug)"]

    for row in range(2, ws.max_row + 1):
        question = ws.cell(row, q_col).value
        if not question:
            continue
        existing = str(ws.cell(row, h_col).value or "")
        if TIMING_MARK in existing and not args.overwrite:
            continue
        timing = existing.split(TIMING_MARK)[-1] if TIMING_MARK in existing else existing
        vector = embeddings.embed_query(str(question))
        hits = store.similarity_search_with_score_by_vector(embedding=vector, k=TOP_K)
        context = _format_docs([doc for doc, _ in hits])
        text = ILLEGAL_CHARACTERS_RE.sub("", context)
        if len(text) > MAX_CELL - 500:
            print(f"  warning: row {row} chunk text truncated to fit one Excel cell")
            text = text[: MAX_CELL - 500]
        ws.cell(row, h_col).value = text + (TIMING_MARK + timing if timing else "")
        print(f"{ws.cell(row, headers['ID']).value}: {len(hits)} chunks")

    wb.save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
