# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Backend (FastAPI) — from project root
uvicorn backend.main:app --reload          # Start API server on port 8000

# Frontend (React + Vite) — from frontend/
cd frontend && npm run dev                 # Start dev server on port 5173
npm run build                              # Production build
npm run lint                               # ESLint
npm run preview                            # Preview production build

# Data pipeline (Python) — from project root, in order:
python scripts/download_pubmed.py          # Download PubMed abstracts via Entrez API
python scripts/clean_data.py               # Tokenize, lemmatize, remove stopwords
python scripts/train_models.py             # Train Word2Vec (Skip-gram) models
python scripts/batch_build_graph.py        # Generate all static HTML graphs
```

There are no automated tests.

## Architecture

This is a **medical NLP application** that generates interactive knowledge graphs from word embeddings. Three layers:

### Backend (`backend/`)

FastAPI app with CORS (all origins). Two source files:

- `main.py` — 5 endpoints:
  - `GET /` — health check
  - `GET /diseases` — list 5 supported diseases
  - `GET /graph/{disease}` — force-directed graph data (nodes + links)
  - `GET /similar/{disease}/{word}` — on-demand word expansion (click a node)
  - `GET /embedding/{disease}` — t-SNE 2D coordinates with KMeans cluster IDs
- `graph_builder.py` — all ML logic. Loads pretrained Word2Vec models (`models/*.model`), builds two-level graphs, runs t-SNE+KMeans for the embedding view. Models are **reloaded from disk on every request** (no caching).

### Frontend (`frontend/`)

React 19 + Vite + react-router-dom v7 + ECharts. Three pages:

- `/` → `GraphView.jsx` — Force-directed graph. Click nodes to expand via `/similar/{disease}/{word}`. Includes a client-side node search.
- `/embedding` → `EmbeddingView.jsx` — 2D scatter plot of the t-SNE semantic space, colored by cluster.
- `/cluster` → `ClusterPage.jsx` — Same `/embedding/{disease}` data, grouped by cluster into card grids.

All API calls use **hardcoded `http://127.0.0.1:8000`** URLs directly (no env config, no Vite proxy).

### Data Pipeline (`scripts/`)

Linear pipeline run in order:

1. **`download_pubmed.py`** — Queries PubMed Entrez API for each disease (2018–2025, max 3000 papers), saves raw abstracts to `data/<disease>/abstracts.txt`
2. **`clean_data.py`** — Lowercases, removes numbers/punctuation/stopwords, lemmatizes (NLTK WordNet), saves tokenized sentences to `data/<disease>/clean_sentences.txt`
3. **`train_models.py`** — Trains Gensim Word2Vec (Skip-gram, vector_size=200, window=5, min_count=3, epochs=15) per disease. Outputs `models/<disease>.model` (binary) and `models/<disease>.vector` (text)
4. **`build_graph.py`** / **`batch_build_graph.py`** — Generates static HTML knowledge graphs using PyVis (vis.js). The backend serves live graph data instead; these HTML files are standalone visualizations.

### Shared config (`config.py`)

Maps disease keys to their Word2Vec query words:

```python
DISEASES = {
    "diabetes": "diabetes",
    "lung_cancer": "lung",       # note: key ≠ query word
    "hepatitis": "hepatitis",
    "gastroenteritis": "gastroenteritis",
    "hypertension": "hypertension"
}
```

## Key Design Details

- **Two-level graph strategy** in `graph_builder.py`: first-level terms (top 12, similarity ≥ 0.45), second-level terms (top 4 per first-level term, similarity ≥ 0.55). Stopwords are filtered at both levels. Constants `TOP_N=12`, `SECOND_N=4`, `FIRST_THRESHOLD=0.45`, `SECOND_THRESHOLD=0.55`.
- **Stopword lists** exist in two places: `clean_data.py` (NLTK stopwords + 45 medical stopwords + 28 noise words like "university", "china", "doi") and `graph_builder.py` (`GRAPH_STOPWORDS` — 20 generic medical/academic terms). They are independent and not shared.
- **Models directory** is hardcoded in both `graph_builder.py` and `main.py`. The `main.py` path (`E:\code\DiaWordEmb\models`) is an absolute Windows path that will break on other machines.
- **Graph node categories**: 0 = disease center (size 60), 1 = primary related term (size 35), 2 = secondary related term (size 22).
- **t-SNE** uses `perplexity=12`, `random_state=42`, `init="pca"`. KMeans uses `n_clusters=5`, `random_state=42`. Both are in `graph_builder.py`.

## Known Issues

- **`GraphView.jsx`**: Click handler is registered inside `loadGraph()`, which runs on every disease change. Old handlers are never removed, causing handler accumulation and potential memory leaks.
- **`graph_builder.py`**: Second-level word expansion in `build_graph_data()` uses bare `except: continue`, silently skipping OOV words with no logging.
- **Hardcoded absolute Windows path** in `backend/main.py` (`MODEL_DIR = "E:/code/DiaWordEmb/models"`). Must be updated when running on other machines.
- **No Python dependency manifest**: there is no `requirements.txt` or `pyproject.toml`. Dependencies must be inferred from the `.venv` (key ones: fastapi, uvicorn, gensim, scikit-learn, nltk, biopython, pyvis, numpy, pydantic, matplotlib, networkx).
