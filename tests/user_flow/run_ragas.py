"""Score the RAG answers in the evaluation workbook with RAGAS.

Run from the repo root (needs GOOGLE_API_KEY in the environment):

    uv run --with ragas --with langchain-google-genai --with openpyxl \
        python tests/user_flow/run_ragas.py \
        --input tests/user_flow/RAG_Evaluation_Suite.xlsx \
        --output tests/user_flow/ragas.xlsx

Per answerable question (Answerable? == "Yes") it writes two values into the
RAGAS_Faithfulness and RAGAS_Context_Precision columns:
  - Faithfulness: are the claims in RAG_Answer supported by the retrieved chunks?
  - Context precision (with reference): are relevant chunks ranked first,
    judged against Reference_Answer?
The input workbook is never modified; scores go to a copy.
"""

import argparse
import asyncio
import os
import re
import warnings

from openpyxl import load_workbook

warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: E402
from ragas import SingleTurnSample  # noqa: E402
from ragas.llms import LangchainLLMWrapper  # noqa: E402
from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference  # noqa: E402

SHEET = "50_QA_Eval"
# Lines such as '"embedding_seconds":22.859' are timing debug output, not chunks.
TIMING_LINE = re.compile(r'^\s*"?\w+_seconds"?\s*:')


def split_chunks(text: str, separator: str) -> list[str]:
    text = text.split("\n\n[timing]\n")[0]  # drop the timing block fill_chunks.py keeps
    parts = re.split(separator, text) if separator else [text]
    return [p.strip() for p in parts if p and p.strip()]


def is_timing_only(text: str) -> bool:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return bool(lines) and all(TIMING_LINE.match(ln) for ln in lines)


def column_index(ws, header: str) -> int:
    for cell in ws[1]:
        if cell.value == header:
            return cell.column
    raise SystemExit(f"Column '{header}' not found in {SHEET}; use the v2 workbook.")


async def score_row(faith, precision, sample):
    return (
        await faith.single_turn_ascore(sample),
        await precision.single_turn_ascore(sample),
    )


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="gemini-3.8-flash", help="judge LLM")
    ap.add_argument(
        "--chunk-sep",
        default=r"\n\n---\n\n",
        help="regex separating chunks inside RAG_Chunks (default: the app's context separator)",
    )
    ap.add_argument("--only", help="comma-separated IDs, e.g. Q01,Q02 (for spot checks)")
    ap.add_argument("--overwrite", action="store_true", help="re-score filled rows")
    args = ap.parse_args()

    if not os.environ.get("GOOGLE_API_KEY"):
        raise SystemExit("Set GOOGLE_API_KEY first.")

    wb = load_workbook(args.input)
    ws = wb[SHEET]
    col = {
        name: column_index(ws, name)
        for name in (
            "ID",
            "Answerable?",
            "Question",
            "Reference_Answer",
            "RAG_Answer",
            "RAG_Chunks (Debug)",
            "RAGAS_Faithfulness",
            "RAGAS_Context_Precision",
        )
    }
    only = {s.strip() for s in args.only.split(",")} if args.only else None

    judge = LangchainLLMWrapper(ChatGoogleGenerativeAI(model=args.model, temperature=0))
    faith = Faithfulness(llm=judge)
    precision = LLMContextPrecisionWithReference(llm=judge)

    scored = skipped = 0
    for row in range(2, ws.max_row + 1):
        qid = ws.cell(row, col["ID"]).value
        if not qid or str(ws.cell(row, col["Answerable?"]).value).strip().lower() != "yes":
            continue
        if only and qid not in only:
            continue
        if not args.overwrite and ws.cell(row, col["RAGAS_Faithfulness"]).value is not None:
            continue

        answer = ws.cell(row, col["RAG_Answer"]).value
        reference = ws.cell(row, col["Reference_Answer"]).value
        raw = str(ws.cell(row, col["RAG_Chunks (Debug)"]).value or "")
        if not answer or not reference or not raw or is_timing_only(raw.split('\n\n[timing]\n')[0]):
            print(f"{qid}: skipped (missing answer/reference, or RAG_Chunks has no chunk text)")
            skipped += 1
            continue

        sample = SingleTurnSample(
            user_input=str(ws.cell(row, col["Question"]).value),
            response=str(answer),
            retrieved_contexts=split_chunks(raw, args.chunk_sep),
            reference=str(reference),
        )
        try:
            f, p = await score_row(faith, precision, sample)
        except Exception as exc:  # keep going; one bad row should not stop the run
            print(f"{qid}: failed ({type(exc).__name__}: {exc})")
            skipped += 1
            continue
        ws.cell(row, col["RAGAS_Faithfulness"]).value = round(float(f), 3)
        ws.cell(row, col["RAGAS_Context_Precision"]).value = round(float(p), 3)
        print(f"{qid}: faithfulness={f:.3f} context_precision={p:.3f} ({len(sample.retrieved_contexts)} chunks)")
        scored += 1

    wb.save(args.output)
    print(f"Scored {scored}, skipped {skipped}. Saved {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
