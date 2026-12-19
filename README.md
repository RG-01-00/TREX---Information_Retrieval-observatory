<div align="center">

# NIMBUS
### Information Retrieval Observatory

**Explore. Retrieve. Evaluate.**

An interactive platform for experimenting with information retrieval, semantic search, ranking, and evaluation across research datasets.

<p>
  <a href="#features">Features</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#api">API</a>
</p>

</div>

---

## About

NIMBUS is an Information Retrieval (IR) experimentation platform that brings classical retrieval, semantic search, hybrid ranking, reranking, and evaluation into one observatory.

It combines a **FastAPI/Python backend** with a **React + Vite frontend** to make retrieval methods easier to explore, compare, and evaluate.

## Features

<table>
<tr>
<td width="50%">

### 🔎 Multi-model retrieval
Explore and compare **VSM, LSI, Dense, Hybrid, and Hybrid + Reranker** search methods.

</td>
<td width="50%">

### 🧠 Semantic search
Use dense representations and pretrained Sentence Transformer models to retrieve semantically relevant documents.

</td>
</tr>
<tr>
<td>

### 📊 Evaluation & benchmarking
Evaluate retrieval performance and inspect result tables and precision–recall curves.

</td>
<td>

### ↗️ Reranking
Experiment with cross-encoder reranking to refine the order of retrieved documents.

</td>
</tr>
<tr>
<td>

### 📚 Dataset exploration
Load supported IR datasets, search individual collections, or retrieve across datasets.

</td>
<td>

### 🧩 RAG experiments
Explore retrieval-augmented generation through the integrated RAG backend.

</td>
</tr>
<tr>
<td colspan="2">

### 🧪 LSI analysis
Inspect latent semantic indexing performance, dimensionality, and singular values.

</td>
</tr>
</table>

## Technology

| Area | Stack |
|---|---|
| API | Python, FastAPI, Uvicorn |
| Retrieval & evaluation | NumPy, SciPy, Pandas, scikit-learn |
| NLP & semantic models | NLTK, Sentence Transformers |
| Dataset access | ir-datasets |
| Frontend | React, JavaScript, Vite |
| Visualizations & motion | D3.js, Three.js, GSAP, Motion |
| Styling | Tailwind CSS |
| AI integration | Google GenAI SDK |

## Architecture

```text
                 ┌──────────────────────────┐
                 │     React Frontend      │
                 │      Vite · UI          │
                 └────────────┬─────────────┘
                              │ HTTP API
                 ┌────────────▼─────────────┐
                 │       FastAPI            │
                 │ Search · Compare · Eval  │
                 └────────────┬─────────────┘
                              │
        ┌─────────────────────┼────────────────────┐
        ▼                     ▼                    ▼
┌──────────────┐     ┌────────────────┐    ┌──────────────┐
│ Retrieval    │     │ Dataset Loader │    │ RAG Router  │
│ VSM / LSI /  │     │ Docs · Queries │    │              │
│ Dense /Hybrid│     │ · Relevance    │    │              │
└──────────────┘     └────────────────┘    └──────────────┘
```

## Project Structure

```text
.
├── backend/
│   ├── main.py
│   ├── engine.py
│   ├── retrievers.py
│   ├── evaluation.py
│   ├── benchmark.py
│   ├── confidence.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── rag.py
│   ├── requirements.txt
│   └── data/                 # Downloaded datasets / generated data
├── src/
│   ├── components/
│   ├── lib/
│   ├── styles/
│   ├── App.jsx
│   └── main.jsx
├── public/
├── download_datasets.py
├── package.json
├── bun.lock
├── .env.example
└── README.md
```

## Getting Started

### Requirements

- Python 3.10+
- Node.js version compatible with Vite 8
- npm or Bun
- Git

### 1. Clone the repository

```bash
git clone git@github.com:RG-01-00/TREX---Information_Retrieval-observatory.git
cd TREX---Information_Retrieval-observatory
```

### 2. Install backend dependencies

Create and activate a virtual environment:

```bash
python -m venv .venv
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

**Windows**
```powershell
.venv\Scripts\activate
```

Install the Python packages:

```bash
pip install -r backend/requirements.txt
```

### 3. Configure environment variables

If the project requires API credentials or local configuration, create your environment file:

```bash
cp .env.example .env
```

Fill in the required values locally. **Do not commit real API keys or credentials.**

### 4. Download and prepare datasets

Run the dataset utility from the repository root:

```bash
python download_datasets.py
```

It iterates over the datasets configured in `backend.data_loader` and loads their documents, queries, and relevance judgments. First-time downloads may take a while and require an internet connection.

### 5. Launch the backend

From the repository root:

```bash
uvicorn backend.main:app --reload --port 8000
```

Backend endpoints:

- API root: http://localhost:8000
- Interactive Swagger documentation: http://localhost:8000/docs

On startup, the backend initializes the bi-encoder and cross-encoder and attempts to preload configured datasets. Initial startup may take time while models or datasets are downloaded and loaded.

### 6. Launch the frontend

Open another terminal at the repository root.

**npm**
```bash
npm install
npm run dev
```

**Bun**
```bash
bun install
bun run dev
```

Open the Vite URL shown in the terminal. The configured development port is **3000**:

http://localhost:3000

Keep the backend running in the first terminal while using the frontend.

> **CORS note:** The backend currently allows browser origins on ports `5173` by default. If the frontend on port `3000` is blocked by CORS, add `http://localhost:3000` and `http://127.0.0.1:3000` to the `allow_origins` list in `backend/main.py`, then restart the backend.

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Check API status |
| `/api/datasets` | GET | List available datasets |
| `/api/search` | POST | Search using a selected retrieval method |
| `/api/compare` | POST | Compare retrieval models for a query |
| `/api/eval` | GET | Evaluate a dataset and return PR curves |
| `/api/lsi` | GET | Return LSI metrics and singular values |

### Example search request

`POST /api/search`

```json
{
  "query": "information retrieval and semantic search",
  "model": "Dense",
  "dataset": "cisi",
  "top_k": 10,
  "use_rerank": false
}
```

Available model names in the comparison endpoint:

```text
VSM
LSI
Dense
Hybrid
Hybrid + Reranker
```

## Troubleshooting

<details>
<summary><strong>Dataset download or loading fails</strong></summary>

Check your internet connection, dataset configuration, and the dataset loader in `backend/data_loader.py`. Confirm that the dataset files or caches are accessible.
</details>

<details>
<summary><strong>Backend startup is slow</strong></summary>

The application loads bi-encoder and cross-encoder models and preloads configured datasets during startup. The first run may require model downloads and dataset preparation.
</details>

<details>
<summary><strong>Frontend cannot connect to the API</strong></summary>

Make sure the backend is running on port 8000 and verify the frontend API base URL. Also check the backend CORS origins, especially when Vite is running on port 3000.
</details>

<details>
<summary><strong>Missing Python packages</strong></summary>

Activate the virtual environment and reinstall dependencies:

```bash
pip install -r backend/requirements.txt
```
</details>

## Contributing

Ideas, bug reports, experiments, and contributions are welcome. Feel free to open an issue or pull request to suggest retrieval methods, datasets, evaluation techniques, or interface improvements.

---

<div align="center">

**NIMBUS — Information Retrieval Observatory**

*Making retrieval research interactive.*

</div>
