# Network architecture

These diagrams show external network boundaries for the shared app and each
retrieval mode. Files Mode and Ingestor Mode are alternatives; a chat request uses
only the selected mode. In every mode the Streamlit app calls the embedding
service and Qdrant by itself; they never call each other.

## Shared app connection

```mermaid
flowchart TB
    Browser["Browser"]
    Storage["Browser localStorage<br/>random browser ID only"]
    App["Streamlit app"]
    Cache["Process-local retrieval/model cache"]
    Gemini["Google Gemini chat API"]

    Browser <-->|"HTTPS / WSS"| App
    Browser <-->|"Streamlit component channel"| Storage
    App <--> Cache
    App -->|"HTTPS: grounded chat completion"| Gemini
```

## Files Mode

Files Mode communicates with Gemini and Qdrant; it does not use Modal.

```mermaid
flowchart TB
    Files["Local PDF files"]
    App["Streamlit app"]
    Embeddings["Google Gemini embedding API"]
    Collection[("Qdrant Files collection")]

    Files -->|"read and chunk locally"| App
    App <-->|"HTTPS: document and query embeddings"| Embeddings
    App <-->|"HTTPS: sync files and search"| Collection
```

## Ingestor Mode

In the deployed Streamlit app, BGE-M3 query embeddings use the remote Modal
endpoint. A local BGE-M3 query model is an alternative for deployments that
run the model inside the Streamlit app process.

```mermaid
flowchart TB
    JSONL["Pre-crawled JSONL corpus"]
    GCS["Optional Google Cloud Storage"]
    Ingestor["Ingestor"]
    IngestModel["Local BGE-M3 document model"]
    App["Streamlit app"]
    Backend{"Query embedding backend"}
    LocalModel["Local BGE-M3 query model"]
    Modal["Optional Modal endpoint"]
    Collection[("Qdrant BGE-M3 collection")]
    HF["Hugging Face model artifacts"]

    JSONL --> Ingestor
    GCS -. "optional HTTPS input" .-> Ingestor
    Ingestor -->|"in-process request"| IngestModel
    IngestModel -->|"document vectors"| Ingestor
    Ingestor -->|"HTTPS: upload vectors"| Collection

    App --> Backend
    Backend -->|"local"| LocalModel
    Backend -->|"remote HTTPS"| Modal
    LocalModel -->|"query vector"| App
    Modal -->|"query vector"| App
    App -->|"HTTPS: search collection"| Collection

    IngestModel -. "download if not cached" .-> HF
    LocalModel -. "download if not cached" .-> HF
    Modal -. "download/cache model" .-> HF
```
