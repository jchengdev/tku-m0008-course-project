# 🏥 Taiwan International Student Healthcare & Admin Explainer (TKU M0008 Course Project)

A RAG-based AI assistant designed to provide accurate, context-grounded information on healthcare, National Health Insurance (NHI), ARC, and administrative procedures for international students in Taiwan. Built with **Streamlit**, **LangChain**, **Qdrant**, and **Google Gemini**, managed modernly using **`uv`**.

## 📂 Project Structure

```text
tku-m0008-course-project/
│
├── docs/
│   ├── high-level-architecture.md # Main components and retrieval modes
│   ├── network-architecture.md    # External services and network flows
│   └── user-flows.md              # High-level index preparation and question flows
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
   GOOGLE_API_KEY = "your_gemini_api_key"
   QDRANT_API_KEY = "your_qdrant_api_key"
   ```

   For remote BGE-M3 retrieval, add these optional settings:

   ```toml
   BGE_EMBEDDING_BACKEND = "remote"
   BGE_EMBEDDING_ENDPOINT_URL = "https://YOUR-MODAL-ENDPOINT.modal.run"
   BGE_EMBEDDING_API_KEY = "your_endpoint_token"
   ```

   Create the Qdrant key in Qdrant Cloud. The secrets file is excluded by
   `.gitignore`; never commit API keys. Both `GOOGLE_API_KEY` and
   `QDRANT_API_KEY` must be configured in Streamlit secrets or environment
   variables.

## ▶️ 5. Running the Application

Start the app with:

```bash
uv run streamlit run app.py
```

In WSL, add `--server.headless true` if the browser cannot open automatically.
For local PDF testing, place your own permitted PDFs in `data/files/` (ignored
by Git).

The app currently supports two retrieval options:

- **Local PDFs · Gemini embeddings** reads PDFs from `data/files/` and uses
  `gemini-embedding-001`. It creates or updates the app-managed
  `tku_admin_pdf_gemini_embedding_001_v1` Qdrant collection. Confirm
  initialization in the sidebar before indexing. The default collection
  removes chunks for deleted PDFs; alternate collections are not cleaned up.
- **Crawled records · BGE-M3** searches a separate collection populated by the
  ingestion tool. Choose a collection only if its vectors use the matching
  embedding model and settings; matching dimensions alone do not ensure
  compatibility.

The collection selector filters by vector dimensions and cosine distance. In
Debug mode, the sidebar also shows point/index statistics. Run one app instance
while initially indexing a collection.

Initialization confirmation is remembered for that browser and selected
index while the app process is running, across tabs and page reloads. A server
restart or cleared browser storage requires confirmation again.

### BGE-M3 ingestion

The separate `ingestion/` app indexes crawled JSONL records into Qdrant. From
the repository root:

```bash
uv sync --project ingestion
uv run --project ingestion streamlit run ingestion/app.py
```

It defaults to `data/crawled/scraped.jsonl`.

Configure `QDRANT_API_KEY` in `.streamlit/secrets.toml` or the environment. The
tool previews the corpus, skips unverified candidate records by default, and
saves a local resume checkpoint. Temporary Qdrant upload network errors are
retried automatically; if retries are exhausted, restore the connection and
start/resume ingestion again. Clearing the checkpoint does not delete existing
Qdrant data. BGE-M3 downloads several gigabytes on first use; test with a small
batch before processing a large corpus.

### BGE-M3 retrieval backend

Choose the BGE-M3 backend with `BGE_EMBEDDING_BACKEND`:

- **`local` (default):** The app runs BGE-M3 on the same machine/container as
  Streamlit. Install its optional dependencies with
  `uv sync --python 3.11 --extra local-bge`.
- **`remote`:** The app sends embedding requests to a separately hosted BGE-M3
  endpoint. Set `BGE_EMBEDDING_BACKEND = "remote"` plus the endpoint URL and
  token in Section 4. Do not install the `local-bge` extra for this option.

The remote endpoint must accept bearer-authenticated `POST {"texts": [...]}`
requests and return one 1,024-dimensional BGE-M3 vector per text.

### Gemini chat model

Choose the chat model in the sidebar. This does not change the embedding model
or re-index documents.

### Debug mode

Debug mode shows retrieval details, prompts, and timings. It may display user
questions and retrieved document text, so keep it off on shared deployments
unless that information may be exposed.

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
