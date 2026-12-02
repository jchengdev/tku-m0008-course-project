# 🏥 Taiwan International Student Healthcare & Admin Explainer (TKU M0008 Course Project)

A RAG-based AI assistant designed to provide accurate, context-grounded information on healthcare, National Health Insurance (NHI), ARC, and administrative procedures for international students in Taiwan. Built with **Streamlit**, **LangChain**, **Qdrant**, and **Google Gemini**, managed modernly using **`uv`**.

## 📂 Project Structure

```text
tku-m0008-course-project/
│
├── .devcontainer/
│   └── devcontainer.json  # VS Code development container configuration
├── .streamlit/
│   └── secrets.toml       # Local API key storage (ignored by Git — never commit!)
├── .venv/                 # Isolated Python environment (ignored by Git)
├── data/
│   ├── files/             # Local-only PDFs for testing (ignored by Git)
│   ├── crawled/
│   │   └── scraped.jsonl  # Crawled records for the separate ingestor
│   └── sources/
│       └── main.json      # Configured source URLs and host rules
├── ingestion/
│   ├── app.py             # Ingestion app entry point
│   ├── auth.py            # Qdrant API key resolution
│   ├── config.py          # Ingestion UI defaults and config construction
│   ├── processor.py       # JSONL preview, embedding, and Qdrant upserts
│   ├── ui.py              # Streamlit interface and event handling
│   ├── pyproject.toml     # Isolated dependencies for the ingestor
│   ├── tests/
│   │   └── test_processor.py
│   └── uv.lock            # Pinned ingestor dependencies
├── src/
│   ├── auth.py            # Gemini and Qdrant Cloud credential resolution
│   ├── config.py          # Paths, model names, and app settings
│   ├── rag.py             # Shared answer-generation and citation behavior
│   ├── rag_debug.py       # RAG debug traces and Qdrant vector diagnostics
│   ├── retrieval/
│   │   ├── bge.py         # BGE-M3 embeddings and Qdrant collection resources
│   │   ├── factory.py     # Selects an index provider and builds the shared RAG
│   │   └── gemini_pdf.py  # Gemini embeddings and PDF/Qdrant indexing
│   ├── sidebar.py         # Sidebar controls and selected app settings
│   ├── ui.py              # Main page, chat UI, and user-facing messages
│   └── ui_debug.py        # Diagnostic trace and vector rendering
├── .gitattributes         # Enforces LF line endings for cross-platform Git sync
├── .gitignore             # Excludes local environments, secrets, vector DB, and OS files
├── .python-version        # Pins Python 3.11 across machines
├── app.py                 # Streamlit entry point and retrieval/chat orchestration
├── pyproject.toml         # Project metadata and dependencies
├── README.md              # Project setup and usage guide
└── uv.lock                # Pinned dependency lockfile
```

## 🚀 1. Clone the Repository & Configure Git

Open your terminal (Bash, WSL, or Windows PowerShell), clone the repository, and open it in VS Code:

```bash
git clone https://github.com/jchengdev/tku-m0008-course-project.git
cd tku-m0008-course-project
code .
```

### Cross-Platform Git Line Endings (`CRLF` vs. `LF`)

To prevent line-ending conflicts between Windows and Linux/WSL teammates, ensure `.gitattributes` and `.gitignore` are committed in the repository root and configure your local Git client:

- **Linux / WSL / macOS:**

  ```bash
  git config --global core.autocrlf input
  ```

- **Full Windows:**

  ```powershell
  git config --global core.autocrlf true
  ```

### Recommended VS Code Extensions

Install the following extensions for the best development experience:

- **Python** (`ms-python.python`)
- **Ruff** (`charliermarsh.ruff`)
- **Rainbow CSV** (`mechatroner.rainbow-csv`)

## 💻 2. System Preparation (Linux / Ubuntu / WSL)

If you are running on Ubuntu or WSL, update your system packages and install standard build headers before setting up Python tools:

```bash
sudo apt update
sudo apt upgrade -y
sudo apt install -y pkg-config python3-dev libdbus-1-dev libcairo2-dev libgirepository1.0-dev
```

*(Note: Keep your system updated periodically whenever needed using `sudo apt update && sudo apt upgrade`.)*

## 🐍 3. Environment Setup (`uv` + Python 3.11)

We use **`uv`** with **Python 3.11** across all operating systems to guarantee consistent dependency resolution and package compatibility, avoiding compilation issues on bleeding-edge Python versions (e.g., Python 3.15).

### Step A: Install `uv`

- **Linux (Ubuntu / WSL) & macOS:**

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

- **Full Windows (PowerShell):**

  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

  *(Close and reopen PowerShell after installation so the updated `PATH` takes effect.)*

### Step B: Configure Python 3.11 & Virtual Environment

Run these commands inside the project root directory (works identically on Linux, WSL, and Windows PowerShell):

```bash
# Initialize uv workspace configuration (skip if pyproject.toml already exists)
uv init --no-package

# Install and pin Python 3.11
uv python install 3.11
uv python pin 3.11

# Create the isolated virtual environment
uv venv --python 3.11

# Verify active Python version (should output Python 3.11.x)
uv run python --version
```

### Step C: Install Project Dependencies

- **If syncing an existing repository (`pyproject.toml` and `uv.lock` are already present):**

  ```bash
  uv sync
  ```

- **If setting up dependencies from scratch:**

  ```bash
  uv add streamlit langchain langchain-google-genai langchain-qdrant langchain-text-splitters pypdf pandas scikit-learn numpy
  ```

## 🔑 4. API Key Configuration (Local Development)

To run the application locally, provide your Google Gemini API key by setting up a local secrets file:

1. Create the `.streamlit` directory in your project root:
   - **Linux / WSL / macOS:** `mkdir -p .streamlit`
   - **Windows (PowerShell):** `New-Item -ItemType Directory -Force -Path .streamlit`
2. Create `.streamlit/secrets.toml` and add your key:

   ```toml
   GOOGLE_API_KEY = "your_actual_gemini_api_key_here"
   QDRANT_API_KEY = "your_qdrant_cloud_api_key"
   ```

   Create an API key in Qdrant Cloud for the cluster. The endpoint is already configured for your cluster. The file is excluded by `.gitignore`; never commit API keys. `GOOGLE_API_KEY` can also be entered in the sidebar, while the Qdrant API key must be configured in secrets or an environment variable.

## ▶️ 5. Running the Application

1. **Confirm Reference Documents:**
   Ensure `data/files/` contains your curated official PDF guides (e.g., Taiwan NHI guides, ARC handbooks) before running the app:
   - **Linux / WSL / macOS:** `mkdir -p data/files`
   - **Windows (PowerShell):** `New-Item -ItemType Directory -Force -Path data/files`

2. **Start the Streamlit Server:**
   Because `uv run` automatically routes execution through `.venv`, you do not need platform-specific activation scripts (`source .venv/bin/activate` vs. `.venv\Scripts\activate`):
   - **Linux (Desktop), macOS, & Full Windows:**

     ```bash
     uv run streamlit run app.py
     ```

   - **Linux inside WSL (Windows Subsystem for Linux):** Pass `--server.headless true` to prevent browser launch errors:

     ```bash
     uv run streamlit run app.py --server.headless true
     ```

### Current PDF testing: local files + Gemini embeddings

For local development and testing, put PDFs in `data/files/`. This folder is
ignored by Git, so the documents remain on your machine and are not committed
or shared. Each developer should supply their own permitted
test documents locally.

The current PDF retrieval option reads those local PDFs, splits them into
1,000-character chunks with 200 characters of overlap, and creates
3,072-dimensional embeddings with `gemini-embedding-001`. The app connects
directly to the configured Qdrant Cloud cluster using `QDRANT_API_KEY`. On
first startup, it creates the cloud collection
`tku_admin_pdf_gemini_embedding_001_v1` and uploads the chunks and embeddings.
Subsequent startups compare stable chunk IDs and only embed changed or missing
PDFs; removed PDFs are deleted from that app-managed collection. Keep this
collection dedicated to this app's PDF index.

Indexing runs in the app's runtime (your computer for local runs, or the
Streamlit Cloud instance when deployed); embedding requests go to Gemini and
vectors are stored in Qdrant Cloud. Indexing the same collection from multiple
app instances at the same time is not coordinated, so run a single instance
during initial indexing.
In PDF/Gemini mode, the app asks for confirmation before creating embeddings
or uploading/updating PDF chunks in Qdrant. The notice appears in the main
panel, with the **Initialize retrieval** button in the sidebar above the Gemini
chat model selector. Changing the selected collection or local PDF files
requires confirming initialization again.

The **Collection** selector is available for both the PDF/Gemini and
BGE-M3 retrieval routes. It lists collections with the route's expected
unnamed cosine-vector dimension (3,072 for Gemini or 1,024 for BGE-M3) and
defaults to that route's existing collection. Dimension compatibility does not
prove that a collection was created with the same embedding model; only select
a collection whose vectors were generated with the matching model and settings.
In Debug mode, below the document list or BGE-M3 backend label, the sidebar
shows the collection's point count, vector dimensions and distance metric,
plus the indexed-vector count and collection status.
For PDF/Gemini indexing, the default collection is the app-managed index that
cleans up stale PDF chunks. If you select another compatible collection, the
app adds/updates matching local PDF sources but does not delete other or stale
points from that collection.

### Planned third retrieval option: PDFs in GCS + Gemini embeddings

The local-PDF option is for development and testing. The planned third option
will read the PDFs from Google Cloud Storage instead of `data/files/` and still
use `gemini-embedding-001` with its own compatible Qdrant index. It will use the
same Gemini-compatible collection selector. This GCS-backed PDF retrieval
option is **not implemented yet**; the current main app only supports local
PDFs with Gemini embeddings and crawled records with BGE-M3. The ingestor's
existing ability to read a crawled JSONL object from GCS is a separate workflow
and does not provide GCS-backed PDF retrieval.

For Streamlit Community Cloud, add `QDRANT_API_KEY` and `GOOGLE_API_KEY` in the
app's **Advanced settings > Secrets**.

### Separate BGE-M3 ingestion tool

The `ingestion/` project is a local-only Streamlit utility for indexing the
crawled JSONL into a separate Qdrant collection. Its dependencies are isolated
so the current PDF/Gemini app remains lightweight by default. The collection is
`tku_admin_scraped_bge_m3_v1`; do not point it at the Gemini PDF collection.

From the repository root, install the isolated environment and start the tool:

```bash
uv sync --project ingestion
uv run --project ingestion streamlit run ingestion/app.py
```

The UI defaults to `data/crawled/scraped.jsonl`. To use a GCS object directly,
select **GCS object** and authenticate locally with Google Application Default
Credentials:

```bash
gcloud auth application-default login
```

Your Google account must have read access to the bucket. Alternatively, download
the object first with `gcloud storage cp gs://BUCKET/OBJECT ./scraped.jsonl` and
select the local file. Set `QDRANT_API_KEY` in the repository's
`.streamlit/secrets.toml` or the environment. The tool previews record and chunk
counts before indexing, excludes unverified candidate records by default, and
stores resume progress locally under `~/.cache/tku-m0008-ingestion/`. Clearing
that checkpoint does not delete Qdrant vectors; use a new collection or
explicitly manage the existing collection when you need a complete re-index.
During indexing, the UI shows the current phase (model loading, Qdrant setup, or
embedding/upload), record and chunk counts, elapsed time, and an estimated
remaining time when a matching dry-run preview is available.

BGE-M3 downloads several gigabytes of model weights the first time it runs.
Start with a small pilot and a modest embedding batch size before indexing the
full corpus. The ingestion tool upserts changed records and removes obsolete
chunks for a record when its text or chunk settings change; it does not yet
remove records that have disappeared entirely from the source JSONL.

### BGE-M3 retrieval backend

The app's **Retrieval index** sidebar selector can switch between the existing
PDF/Gemini index and the crawled BGE-M3 collection. BGE-M3 mode generates query
embeddings with the same model used by the ingestor and searches
`tku_admin_scraped_bge_m3_v1`; answer generation still uses Gemini. It does not
sync PDFs into or modify the BGE-M3 collection. Set
`BGE_EMBEDDING_BACKEND=local` (the default) to run BGE-M3 in the app process, or
`BGE_EMBEDDING_BACKEND=remote` to call a Modal-hosted BGE-M3 endpoint.
When BGE retrieval is selected, the **Collection** selector lists Qdrant
collections with a 1,024-dimensional cosine vector and defaults to
`tku_admin_scraped_bge_m3_v1` when available. Choose another collection only
when its vectors were generated with the same BGE-M3 model and dense-vector
settings; matching dimensions alone do not guarantee embedding compatibility.
The app waits for you to click **Initialize retrieval** before loading or
connecting embedding resources. Detailed initialization stages (including
the selected collection, chunk count, backend, and model-loading progress) are
shown only when **Debug mode** is enabled. Otherwise, initialization uses a
generic spinner. No query is embedded until you submit a question.

#### Local machine: use local BGE-M3

Install the optional dependency group in your local environment, then start the
main app with Python 3.11:

```bash
uv sync --python 3.11 --extra local-bge
uv run --python 3.11 streamlit run app.py
```

Select **Crawled records · BGE-M3 (local)** after the ingestor has uploaded its
first chunks. When configured for a remote endpoint, the selector instead
shows **Crawled records · BGE-M3 (remote)**.

#### Streamlit Community Cloud: use the remote BGE-M3 endpoint

Do **not** install the `local-bge` optional dependency on Streamlit Community
Cloud. The regular project dependencies are sufficient; this avoids installing
PyTorch and downloading the model onto the app instance.

In the Cloud app's **Advanced settings > Secrets**, add the following settings
(alongside the existing `GOOGLE_API_KEY` and `QDRANT_API_KEY`):

```toml
BGE_EMBEDDING_BACKEND = "remote"
BGE_EMBEDDING_ENDPOINT_URL = "https://YOUR-MODAL-ENDPOINT.modal.run"
BGE_EMBEDDING_API_KEY = "your_endpoint_token"
```

The endpoint must accept `POST` JSON shaped as `{"texts": ["..."]}`, require
the matching bearer token in the `Authorization` header, and return
`{"embeddings": [[...]]}` with one 1,024-dimensional BGE-M3 dense vector per
input text. It must use the same `BAAI/bge-m3` model and compatible dense-vector
settings as the ingestor. The app batches remote document embedding requests in
groups of eight; query requests contain one text. Do not use Gemini embeddings
for this collection because they are a different model and dimension.

The root project keeps `FlagEmbedding` as an optional dependency: local
development installs it with `--extra local-bge`, while a remote deployment
must leave that extra uninstalled and set the remote backend secrets above.
Existing PDF/Gemini retrieval remains unchanged regardless of the BGE backend
setting.

### Gemini chat model

Choose a Gemini chat model from the sidebar. The default is `gemini-3.5-flash-lite`.
The list includes the general text-generation models from Gemini 3 and Gemini 4;
preview models are marked. Model availability and quotas depend on your Google AI
project. Changing the chat model does not change the embedding model or re-index
the PDFs.

### Debug mode

Enable **Debug mode** near the bottom of the sidebar to inspect the query
embedding, Qdrant retrieval results and stored-vector samples, the prompt sent
to Gemini, the model response, token usage (when supplied by the model), and
per-step timings. During a request,
the app reports embedding and retrieval progress, shows the Gemini prompt before
sending it, and streams the generated answer into the chat. Full vector values are
shown in expandable panels. The debug toggle is locked while a response is being
generated so the current request's debug setting stays consistent.

Debug output includes user questions, retrieved document text, and prompts. Keep it
disabled on shared or public deployments unless exposing that information is
intentional. API keys are not included in the debug trace.

## 🔄 6. Package Maintenance & Updates

Whenever you need to add, upgrade, or sync project packages:

```bash
# Add a new package
uv add <package_name>

# Upgrade all packages in uv.lock
uv lock --upgrade

# Or upgrade a single specific package (e.g., streamlit)
uv lock --upgrade-package streamlit

# Sync your local .venv with the updated uv.lock
uv sync
```

## ☁️ 7. Deployment to Streamlit Community Cloud

1. Push your repository to GitHub (ensure `app.py`, the `src/` package, `pyproject.toml`, `uv.lock`, `.python-version`, `.gitattributes`, `.gitignore`, and the required files under `data/` are committed).
2. Log in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Click **New app**, select your GitHub repository, branch (`main`), and main file path (`app.py`).
4. Under **Advanced settings > Secrets**, paste your production API key using the exact same TOML format shown in Section 4.
5. Click **Deploy!** Streamlit Community Cloud natively detects `uv.lock` and builds the environment automatically.
