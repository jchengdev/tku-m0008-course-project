# High-level application architecture

The project has two separate runtime applications:

- The **Streamlit UI** serves browser sessions and runs retrieval and
  answer generation.
- The **Ingestor** reads an already-crawled JSONL corpus and writes its
  BGE-M3 vectors to Qdrant. URL crawling itself is upstream of this repository's
  ingestion workflow.

## Main components and retrieval modes

```mermaid
flowchart LR
    Visitor["User"] --> Browser["Browser<br/>Streamlit UI + browser ID"]
    Browser <-->|"HTTPS / WSS"| App["Streamlit UI"]
    App --> Cache["Process-local resource cache"]
    App --> Choice{"Select one mode"}
    App --> Question["User question"]

    subgraph FilesMode["Files Mode"]
        LocalFiles["Local PDF files"]
        FileIndex["Read, chunk, embed with Gemini, and sync files"]
        FileQuery["Gemini query embedding"]
        FilesCollection[("Qdrant Files collection")]
        LocalFiles --> FileIndex
        FileIndex -->|"index vectors"| FilesCollection
        FileQuery -->|"query vector search"| FilesCollection
    end

    subgraph BGEMode["Ingestor Mode"]
        Corpus["Pre-crawled JSONL corpus"]
        Ingestor["Ingestor"]
        IngestModel["BGE-M3 document embeddings"]
        BGEBackend{"Query embedding backend"}
        LocalBGE["Local BGE-M3 model"]
        RemoteBGE["Optional Modal endpoint"]
        BGECollection[("Qdrant BGE-M3 collection")]
        Corpus --> Ingestor --> IngestModel
        IngestModel -->|"index vectors"| BGECollection
        BGEBackend -->|"local"| LocalBGE
        BGEBackend -->|"remote"| RemoteBGE
        LocalBGE -->|"query vector search"| BGECollection
        RemoteBGE -->|"query vector search"| BGECollection
    end

    Choice -->|"Files Mode"| FileQuery
    Choice -->|"Ingestor Mode"| BGEBackend
    Question --> FileQuery
    Question --> BGEBackend
    FilesCollection -->|"retrieved chunks"| Prompt["Build grounded prompt"]
    BGECollection -->|"retrieved chunks"| Prompt
    Prompt --> GeminiChat["Google Gemini chat API"]
    GeminiChat -->|"streamed answer"| Browser
```

The Streamlit UI caches retrieval and model resources within each app process.
Separate app worker processes have separate in-memory caches.
