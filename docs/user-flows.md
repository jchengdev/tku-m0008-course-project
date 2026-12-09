# Main user flows

This diagram summarizes the two main flows: preparing an index and asking a
question with the assistant.

```mermaid
flowchart LR
    Start["Open Streamlit UI"]
    Configure["Select retrieval index and collection"]
    Confirmed{"Confirmed for this browser<br/>and selected index?"}
    Confirm["Confirm Initialize retrieval"]
    Ready["Retrieval resources ready"]
    Ask["Submit a question"]
    Embed["Embed question with selected model"]
    Search["Search selected Qdrant collection"]
    Context["Build prompt with retrieved sources"]
    Answer["Gemini generates a grounded answer"]
    Show["Show streamed answer in chat"]

    Start --> Configure --> Confirmed
    Confirmed -->|"No"| Confirm --> Ready
    Confirmed -->|"Yes"| Ready
    Ready --> Ask --> Embed --> Search --> Context --> Answer --> Show

    subgraph Prepare["Index preparation (before user queries)"]
        Files["Local Files"] --> FilesMode["Files Mode: Gemini embeds and syncs files"]
        Crawled["Crawled JSONL records"] --> IngestorMode["Ingestor Mode: BGE-M3 embeds and uploads"]
    end
    FilesMode --> FilesCollection["Files collection in Qdrant"]
    IngestorMode --> BGECollection["BGE-M3 collection in Qdrant"]
    FilesCollection -. "selected Files Mode index" .-> Search
    BGECollection -. "selected BGE-M3 index" .-> Search
```

The user confirms retrieval before submitting a question. Confirmation prepares
the selected retrieval resources; the question is embedded only after it is
submitted. Files Mode syncs local files into its collection, while Ingestor Mode
populates a separate BGE-M3 collection from crawled JSONL records.

The confirmation identity is a random browser ID stored in `localStorage`. It
preserves the initialization confirmation across page refreshes (F5) and tabs
in the same browser, and is not an account login.
