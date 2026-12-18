# High-level application architecture

The project has two separate runtime applications:

- The **Streamlit app** serves browser sessions and runs retrieval and
  answer generation.
- The **Ingestor** reads an already-crawled JSONL corpus and writes its
  BGE-M3 vectors to Qdrant. URL crawling itself is upstream of this repository's
  ingestion workflow.

## Main components and retrieval modes

```mermaid
flowchart TB
    Visitor["User"] --> Browser["Browser<br/>(Streamlit UI + browser ID)"]
    Browser <-->|"HTTPS / WSS"| App["Streamlit app"]
    App --> Orch["Retrieval orchestrator<br/>(select mode, confirm initialization,<br/>build retrieval path)"]
    Orch --> Cache["Process-local resource cache"]

    subgraph FilesMode["Files Mode"]
        direction LR
        LocalFiles["Local PDF files"] --> FileChunk["Read and chunk locally"] --> FileEmbed["Gemini Embedding<br/>(document embeddings)"]
        FileEmbed -->|"index vectors"| FilesCollection[("Qdrant Files collection")]
        GemEmbed["Gemini Embedding<br/>(query embedding)"]
    end

    subgraph BGEMode["Ingestor Mode"]
        direction LR
        Corpus["Pre-crawled JSONL corpus"] --> Ingestor["Ingestor"] --> IngestModel["Local BGE-M3<br/>(document embeddings)"]
        IngestModel -->|"index vectors"| BGECollection[("Qdrant BGE-M3 collection")]
        BGEBackend{"Query embedding backend"}
        BGEBackend -->|"local"| LocalBGE["Local BGE-M3<br/>(query embedding)"]
        BGEBackend -->|"remote"| RemoteBGE["Modal endpoint<br/>(BGE-M3 query embedding)"]
    end

    Orch -->|"Files Mode"| FilesMode
    Orch -->|"Ingestor Mode"| BGEMode
    FilesMode ~~~ BGEMode

    FilesMode -->|"query embedding"| Search["Streamlit app<br/>(embed question, then search Qdrant)"]
    BGEMode -->|"query embedding"| Search
    Search -->|"search with query vector"| FilesMode
    FilesMode -->|"top 4 chunks"| Search
    Search -->|"search with query vector"| BGEMode
    BGEMode -->|"top 4 chunks"| Search
    Search --> Prompt["Build grounded prompt"]
    Prompt --> GeminiChat["Gemini Chat"]
    GeminiChat -->|"streamed answer"| Browser
```

The retrieval orchestrator ([controller.py](../src/retrieval/controller.py)) sets
up the selected mode once; for each question the Streamlit app then embeds the
question (Gemini Embedding, local BGE-M3 or Modal), searches Qdrant itself, and
sends the retrieved chunks to Gemini Chat. The embedding services never call
Qdrant.

The Streamlit app caches retrieval and model resources within each app process.
Separate app worker processes have separate in-memory caches.
