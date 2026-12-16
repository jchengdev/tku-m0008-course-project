# Simplified functional integration

```mermaid
flowchart LR
    User["User"] <-->|"Questions and answers"| UI["Streamlit UI"]
    Ingestor["Ingestor"] -->|"Indexes crawled records"| Qdrant["Qdrant"]
    UI <-->|"Index files / retrieve context"| Qdrant
    UI <-->|"Generate answers / embed files"| Gemini["Google Gemini"]
    UI <-->|"Remote BGE-M3 embeddings"| Modal["Modal"]
```

In Files Mode, the Streamlit UI indexes local PDFs. In Ingestor Mode, it
retrieves from a collection populated separately by the Ingestor. Modal is
used for remote BGE-M3 query embeddings; a local model is an alternative.
