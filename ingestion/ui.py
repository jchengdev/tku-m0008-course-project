from datetime import timedelta

import streamlit as st

if __package__:
    from .auth import resolve_qdrant_api_key
    from .config import (
        DEFAULT_COLLECTION,
        DEFAULT_LOCAL_SOURCE,
        DEFAULT_QDRANT_URL,
        make_ingestion_config,
    )
    from .processor import (
        CHECKPOINT_PATH,
        QDRANT_UPSERT_MAX_ATTEMPTS,
        IngestionProgress,
        QdrantUpsertError,
        clear_checkpoint,
        ingest_corpus,
        preview_corpus,
    )
else:
    from processor import (
        CHECKPOINT_PATH,
        QDRANT_UPSERT_MAX_ATTEMPTS,
        IngestionProgress,
        QdrantUpsertError,
        clear_checkpoint,
        ingest_corpus,
        preview_corpus,
    )

    from auth import resolve_qdrant_api_key
    from config import (
        DEFAULT_COLLECTION,
        DEFAULT_LOCAL_SOURCE,
        DEFAULT_QDRANT_URL,
        make_ingestion_config,
    )


def main() -> None:
    st.set_page_config(page_title="BGE-M3 Ingestor", page_icon="📚", layout="wide")
    st.title("📚 Document Ingestor")
    st.write(
        "Process the scraped JSONL into a dedicated Qdrant collection using "
        "BGE-M3 multilingual embeddings. This tool runs locally and is separate "
        "from the student-facing RAG app."
    )
    st.warning(
        "BGE-M3 is a multi-gigabyte model. The first run downloads it, and indexing "
        "the full corpus may take a long time and use substantial RAM/CPU."
    )

    source_kind = st.radio(
        "Source location",
        ("Local JSONL file", "GCS object"),
        horizontal=True,
    )
    if source_kind == "Local JSONL file":
        source = st.text_input("JSONL file path", value=DEFAULT_LOCAL_SOURCE)
        st.caption(
            "Use the path to the downloaded file. For example, download from GCS "
            "with `gcloud storage cp gs://BUCKET/OBJECT ./scraped.jsonl` first."
        )
    else:
        source = st.text_input(
            "GCS object URI",
            placeholder="gs://your-bucket/sources/scraped.jsonl",
        )
        st.caption(
            "GCS access uses Application Default Credentials. On your laptop, run "
            "`gcloud auth application-default login` and grant your account read access."
        )

    with st.sidebar:
        st.header("Qdrant Cloud")
        qdrant_url = st.text_input("Cluster URL", value=DEFAULT_QDRANT_URL)
        collection = st.text_input("Collection", value=DEFAULT_COLLECTION)
        st.caption("Set `QDRANT_API_KEY` in `.streamlit/secrets.toml` or the environment.")
        st.divider()
        st.header("Processing")
        st.number_input(
            "Chunk size (characters)",
            min_value=100,
            max_value=8000,
            value=1000,
            step=100,
            key="ingestion_chunk_size",
        )
        st.number_input(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=7900,
            value=200,
            step=50,
            key="ingestion_chunk_overlap",
        )
        st.number_input(
            "Embedding batch size",
            min_value=1,
            max_value=64,
            value=8,
            step=1,
            key="ingestion_embedding_batch",
            help="Lower this if your laptop runs out of memory.",
        )
        st.number_input(
            "Qdrant upsert batch size",
            min_value=1,
            max_value=256,
            value=64,
            step=16,
            key="ingestion_qdrant_batch",
        )
        st.checkbox(
            "Include unverified candidate records",
            value=False,
            key="ingestion_candidates",
            help="Candidate records are marked unverified in the source registry.",
        )

    if not source.strip() or not collection.strip() or not qdrant_url.strip():
        st.info("Enter a source, collection name, and Qdrant URL to continue.")
        return

    config = make_ingestion_config(
        source=source,
        collection=collection,
        chunk_size=st.session_state["ingestion_chunk_size"],
        chunk_overlap=st.session_state["ingestion_chunk_overlap"],
        embedding_batch_size=st.session_state["ingestion_embedding_batch"],
        qdrant_batch_size=st.session_state["ingestion_qdrant_batch"],
        include_candidates=st.session_state["ingestion_candidates"],
    )
    preview_col, process_col = st.columns(2)
    with preview_col:
        preview_clicked = st.button(
            "Scan / dry-run preview",
            width="stretch",
        )
    with process_col:
        process_clicked = st.button(
            "Start / resume indexing",
            type="primary",
            width="stretch",
        )

    if preview_clicked:
        bar = st.progress(0.0)
        status = st.empty()

        def update_preview(records: int, line_number: int) -> None:
            status.write(f"Scanned {records:,} records (line {line_number:,})…")

        with st.spinner("Reading JSONL and estimating chunks; no vectors will be written…"):
            summary = preview_corpus(config, update_preview)
        bar.progress(1.0)
        st.session_state["ingestion_preview"] = (source, config, summary)

    saved_preview = st.session_state.get("ingestion_preview")
    if saved_preview and saved_preview[0] == source and saved_preview[1] == config:
        summary = saved_preview[2]
        left, middle, right = st.columns(3)
        left.metric("Valid records", f"{summary.records:,}")
        middle.metric("Selected records", f"{summary.selected_records:,}")
        right.metric("Estimated chunks", f"{summary.chunks:,}")
        st.caption(
            f"{summary.text_characters:,} selected text characters · "
            f"{summary.skipped_candidates:,} unverified candidates excluded · "
            f"{summary.empty_records:,} empty text records"
        )
        st.dataframe(
            [
                {"Section": section, "Records": count}
                for section, count in sorted(summary.sections.items())
            ],
            hide_index=True,
            width="stretch",
        )

    st.divider()
    with st.expander("Local resume checkpoint"):
        st.caption(
            f"Completed records are cached locally in `{CHECKPOINT_PATH}`. "
            "The checkpoint does not contain document text or API keys. Clear it if "
            "you delete/recreate the Qdrant collection and want to re-embed everything."
        )
        if st.button("Clear local checkpoint"):
            clear_checkpoint()
            st.success("Local progress cleared. Existing Qdrant vectors were not changed.")

    if not process_clicked:
        return

    api_key = resolve_qdrant_api_key()
    if not api_key:
        st.error("Set `QDRANT_API_KEY` in Streamlit secrets or an environment variable.")
        return
    if config.chunk_overlap >= config.chunk_size:
        st.error("Chunk overlap must be smaller than chunk size.")
        return

    progress = st.progress(0.0)
    status = st.empty()
    summary = saved_preview[2] if saved_preview and saved_preview[:2] == (source, config) else None
    total_chunks = summary.chunks if summary else None

    phase_labels = {
        "loading_model": "Loading BGE-M3 model (first run may download several GB)",
        "connecting_qdrant": "Connecting to Qdrant and checking the collection",
        "embedding": "Embedding document chunks and uploading to Qdrant",
        "uploading": "Uploading embedded chunks to Qdrant",
        "retrying_upsert": "Retrying Qdrant upload after a temporary network error",
        "completed": "Ingestion completed",
    }

    def format_duration(seconds: float) -> str:
        return str(timedelta(seconds=max(0, int(seconds))))

    def update_progress(update: IngestionProgress) -> None:
        label = phase_labels.get(update.phase, "Ingestion running")
        if update.phase == "retrying_upsert":
            label = (
                f"{label} ({update.retry_attempt + 1}/"
                f"{QDRANT_UPSERT_MAX_ATTEMPTS} attempts)"
            )
        elif (
            update.phase == "embedding"
            and update.current_batch_start is not None
            and update.current_batch_end is not None
            and update.current_record_chunks is not None
        ):
            record_id = update.current_record_id or "unknown"
            if len(record_id) > 80:
                record_id = f"{record_id[:77]}..."
            label = (
                f"Embedding chunks {update.current_batch_start}-"
                f"{update.current_batch_end} of {update.current_record_chunks} "
                f"for record {record_id}"
            )
        elif update.phase in {"uploading", "retrying_upsert"}:
            label = f"{label} ({update.upload_batch_size:,} chunks)"
        job_status.update(label=label, state="running", expanded=True)
        if total_chunks:
            fraction = min(update.chunks_completed / total_chunks, 1.0)
            progress.progress(
                fraction,
                text=f"{update.chunks_completed:,} / {total_chunks:,} chunks processed",
            )
        elif update.phase in {"loading_model", "connecting_qdrant"}:
            progress.progress(0.0, text=label)

        remaining = "Estimating…"
        if (
            total_chunks
            and update.chunks_embedded >= config.embedding_batch_size
            and update.embedding_seconds >= 10
        ):
            chunks_per_second = update.chunks_embedded / update.embedding_seconds
            remaining_chunks = max(total_chunks - update.chunks_completed, 0)
            remaining = format_duration(remaining_chunks / chunks_per_second)
        elif total_chunks and update.chunks_completed >= total_chunks:
            remaining = "Almost done"

        detail = ""
        if (
            update.phase == "embedding"
            and update.current_batch_start is not None
            and update.current_batch_end is not None
            and update.current_record_chunks is not None
        ):
            detail = (
                f"Current batch: {update.current_batch_start}-"
                f"{update.current_batch_end} of {update.current_record_chunks} "
                f"chunks in record `{update.current_record_id or 'unknown'}`  \n"
            )
        elif update.phase in {"uploading", "retrying_upsert"}:
            detail = (
                f"Current upload: {update.upload_batch_size:,} chunks  \n"
            )

        status.write(
            f"**{label}**  \n"
            f"{detail}"
            f"Records read: {update.lines_read:,} · "
            f"indexed: {update.indexed_records:,} · "
            f"skipped: {update.skipped_records:,}  \n"
            f"Chunks embedded: {update.chunks_embedded:,} · "
            f"uploaded: {update.chunks_upserted:,}  \n"
            f"Elapsed: {format_duration(update.elapsed_seconds)} · "
            f"ETA: {remaining}"
        )

    with st.status("Connecting and starting ingestion…", expanded=True) as job_status:
        try:
            stats = ingest_corpus(
                config,
                api_key,
                qdrant_url.strip(),
                progress_callback=update_progress,
            )
        except QdrantUpsertError as exc:
            job_status.update(
                label="Qdrant upload failed after retries",
                state="error",
                expanded=True,
            )
            st.error(str(exc))
            st.info(
                "Completed records remain in the local resume checkpoint. "
                "After the connection is stable, click **Start / resume indexing** "
                "to continue; any uncheckpointed record will be safely retried. "
                "If the timeout persists, lower the Qdrant upsert batch size."
            )
            return
        progress.progress(1.0, text="Ingestion complete")
        job_status.update(label="Ingestion completed", state="complete", expanded=False)
    st.success(
        f"Indexed {stats['indexed_records']:,} records, skipped "
        f"{stats['skipped_records']:,}, and upserted "
        f"{stats['chunks_upserted']:,} chunks into `{collection}`."
    )
