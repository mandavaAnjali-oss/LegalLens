# LegalLens — Legal Document Assistant

This project builds a retrieval-augmented legal assistant over Indian constitutional provisions, statutes and landmark judgments. It provides:

- PDF ingestion and chunking
- Hybrid retrieval (BM25 + dense embeddings via SentenceTransformers + ChromaDB)
- Cross-encoder reranking for final passage selection
- Citation-aware answer generation
- A small FastAPI server to query the pipeline

Quickstart

1. Create and activate a virtual environment (you already have one):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Index the documents (batch mode):

```powershell
# Index in batches of 256 (adjust batch_size for memory)
python -c "from app.legal_assistant import LegalRAGPipeline; p=LegalRAGPipeline(project_root='.' ); p.index_documents(force_rebuild=True, batch_size=256)"
```

4. Run the API server:

```powershell
uvicorn app.api:app --host 127.0.0.1 --port 8000 --reload
```

5. Query the API:

```powershell
curl -X POST "http://127.0.0.1:8000/query" -H "Content-Type: application/json" -d '{"query":"What does Article 21 protect?","top_k":4,"rerank_top_k":3}'
```

Streamlit UI

You can run an interactive Streamlit UI that directly queries the pipeline:

```powershell
streamlit run app/streamlit_app.py
```

The UI allows rebuilding the index, adjusting retrieval parameters, and viewing citations and passages.

Notes

- For faster model downloads set `HF_TOKEN` environment variable.
- The pipeline persists chunk metadata in `vector_db/chunks.json` and Chroma data in `vector_db/`.
- Full indexing of the supplied corpus may take time and memory; tune `batch_size` accordingly.

Publishing to GitHub
--------------------

I prepared a helper script `push_to_github.ps1` in the repository root that will initialize git, commit the project, and push it to GitHub. It uses the GitHub CLI (`gh`) if available to create the repo under your account; otherwise it will prompt for a remote URL.

To publish the project from Windows PowerShell:

```powershell
# 1) Install Git and GitHub CLI (if not already installed)
# https://git-scm.com/
# https://cli.github.com/

# 2) Run the helper script from the repo root
.\push_to_github.ps1

# The script will prompt for a repo name and visibility. If you prefer, create the repo on github.com and provide the remote URL when prompted.
```
