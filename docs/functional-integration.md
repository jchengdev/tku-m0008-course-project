# Simplified functional integration

```mermaid
flowchart LR
    User["User"] <-->|"Questions and answers"| UI["Streamlit app"]
    Ingestor["Ingestor"] -->|"Indexes crawled records"| Qdrant["Qdrant"]
    UI <-->|"Index files / retrieve context"| Qdrant
    UI <-->|"Generate answers"| Gemini["Gemini Chat"]
    UI <-->|"Remote embeddings"| Embed["Modal or Gemini Embedding"]
```

In Files Mode, the Streamlit app indexes local PDFs. In Ingestor Mode, it
retrieves from a collection populated separately by the Ingestor. The remote
embeddings box shows two alternative providers, one per mode: Modal serves
BGE-M3 (Ingestor Mode; a local model is an alternative) and the Gemini
Embedding API embeds PDFs and queries (Files Mode). Gemini Chat is the
separate generation model.
