# 📌 Project Progress - RAG Pinecone Backend

This file tracks what has been set up so far in the project.

------------------------------------------------------------------------

## ✅ Completed Setup

### 1. **FastAPI App**

-   **File:** `main.py`
-   **Purpose:** Entry point of the backend application. Defines a
    FastAPI app instance with a root `/` route for health check.

### 2. **Configuration Management**

-   **File:** `settings.py`
-   **Purpose:** Centralized configuration loader using `dotenv`.
-   Loads environment variables from `.env`.
-   Stores API keys, model names, and Pinecone settings.

### 3. **Embeddings Module**

-   **File:** `embeddings.py`
-   **Purpose:** Handles embedding generation using
    `sentence-transformers`.
-   Provides reusable methods to:
    -   Load embedding model
    -   Embed text(s) into vector representations

### 4. **Pinecone Client**

-   **File:** `pinecone_client.py`
-   **Purpose:** Utility functions for managing Pinecone vector DB.
-   Supports:
    -   Initializing Pinecone with API key and environment
    -   Creating index if not exists
    -   Fetching index handle for operations
    
### 5. **Document Loader**

- File: src/ingestion/document_loader.py

- Purpose: Handles loading raw text from files.

- Supports .txt and .pdf (via pdfminer.six).

- Provides a single DocumentLoader.load(file_path) method.

### 6. **Text Chunker**

- File: src/ingestion/chunker.py

- Purpose: Splits large documents into overlapping chunks for embedding.

- Default: 500 tokens per chunk, 50-token overlap.

- Implemented as TextChunker.chunk(text) for reusability.

### 7. **Ingestion Pipeline**

- File: src/ingestion/pipeline.py

- Purpose: Orchestrates full ingestion flow.

- Steps: Load → Chunk → Embed (via Embeddings) → Upsert into Pinecone.

- Returns metadata (e.g., number of chunks indexed).

- Uses Embeddings and PineconeClient classes for cleaner abstraction.

### 8. **Document Upload API**

- File: app/routes/documents.py

- Purpose: Exposes an API for uploading and indexing documents.

- Endpoint: POST /documents/upload

- Accepts .txt / .pdf files.

- Runs ingestion pipeline and responds with status + number of chunks indexed.

- Stores uploads under data/uploads/.

9. Retriever

File: src/retriever/retriever.py

Purpose: Retrieves relevant document chunks from Pinecone based on a query.

Uses the Embeddings class to convert the query into a vector.

Returns top-k chunks with metadata including id, score, text, and source.

10. Generator

File: src/generator/generator.py

Purpose: Generates answers using a language model (Hugging Face Transformers) from retrieved context chunks.

Combines retrieved chunks into a prompt along with the user query.

Returns the generated answer as a string.

11. RAG Pipeline Orchestrator

File: src/pipeline/rag_pipeline.py

Purpose: Full orchestration of Retrieval-Augmented Generation (RAG).

Steps:

Retrieve relevant chunks using the Retriever class.

Generate answer using the Generator class.

Returns a structured response containing the query, generated answer, and retrieved chunks.

12. Query API Endpoint

File: app/routes/query.py

Purpose: Exposes a FastAPI endpoint for RAG queries.

Endpoint: POST /query/

Accepts JSON body: {"question": "..."}

Returns structured response with generated answer and metadata from retrieved chunks.

Uses RAGPipeline internally to handle retrieval and generation.

------------------------------------------------------------------------

## 📂 Current Folder Structure (Simplified)

    rag-pinecone-app/
    ├── app/
    │   └── main.py              # FastAPI entry point
    ├── src/
    │   ├── config/
    │   │   └── settings.py      # Loads .env settings
    │   ├── embeddings/
    │   │   └── embeddings.py    # Embedding logic
    │   └── retriever/
    │       └── pinecone_client.py # Pinecone client helpers
    ├── requirements.txt
    └── README.md

------------------------------------------------------------------------

## 🎯 Next Steps

-   Add document ingestion pipeline (PDF/Text loading + chunking).
-   Connect embeddings to Pinecone for upserting vectors.
-   Build retriever + generator orchestration pipeline.
-   Expose API endpoints for:
    -   Uploading documents
    -   Querying with RAG pipeline
-   Add tests and logging.
