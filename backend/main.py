from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.engine import (
    get_dataset_bundle,
    retrieve_with_model,
    format_results,
    evaluate_dataset,
    get_pr_curves,
    retrieve_across_datasets,
    format_multi_results

)
from backend.data_loader import DATASET_NAMES, dataset_catalog
from backend.evaluation import mean_average_precision
from backend.rag import router as rag_router
from backend.retrievers import get_bi_encoder, get_cross_encoder
from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading Nimbus AI models...")
    get_bi_encoder()
    get_cross_encoder()

    print(f"Preloading datasets: {DATASET_NAMES}")
    for name in DATASET_NAMES:
        try:
            get_dataset_bundle(name)
        except Exception as exc:
            print(f"Warning: failed to preload {name} ({exc})")

    print("Nimbus is ready!")
    yield
    print("Nimbus shutting down...")


app = FastAPI(
    title="Nimbus API",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(rag_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str
    model: str = "Dense"
    dataset: str = "cisi"
    top_k: int = Field(default=10, ge=1, le=100)
    use_rerank: bool = False


class CompareRequest(BaseModel):
    query: str
    dataset: str = "cisi"
    top_k: int = Field(default=10, ge=1, le=100)


@app.get("/")
def home():
    return {"message": "Nimbus API is running"}

@app.get("/api/datasets")
def list_datasets():
    return {"datasets": dataset_catalog()}

@app.post("/api/search")
def search(request: SearchRequest):
    try:
        if request.dataset == "all":
            results = retrieve_across_datasets(
                request.model,
                request.query,
                request.top_k,
                request.use_rerank,
            )
            return {
                "query": request.query,
                "model": request.model,
                "dataset": "all",
                "results": format_multi_results(results),
            }

        bundle = get_dataset_bundle(request.dataset)
        results = retrieve_with_model(
            bundle,
            request.model,
            request.query,
            request.top_k,
            request.use_rerank,
        )
        return {
            "query": request.query,
            "model": request.model,
            "dataset": request.dataset,
            "results": format_results(results, bundle.docs),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/api/compare")
def compare(request: CompareRequest):
    try:
        bundle = get_dataset_bundle(request.dataset)
        models = ["VSM", "LSI", "Dense", "Hybrid", "Hybrid + Reranker"]
        return {
            "query": request.query,
            "dataset": request.dataset,
            "comparisons": {
                model: format_results(
                    retrieve_with_model(bundle, model, request.query, request.top_k),
                    bundle.docs,
                )
                for model in models
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/eval")
def evaluation(dataset: str = "cisi"):
    try:
        df = evaluate_dataset(dataset)
        bundle = get_dataset_bundle(dataset)
        pr_curves = get_pr_curves(bundle)

        return {
            "dataset": dataset,
            "results": df.to_dict(orient="records"),
            "pr_curves": pr_curves
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/lsi")
def lsi_info(dataset: str = "cisi"):
    try:
        bundle = get_dataset_bundle(dataset)
        k = bundle.lsi.k

        if k not in bundle.lsi_map_cache:
            results = {
                qid: bundle.lsi.search(bundle.queries[qid])
                for qid in bundle.qrels
            }

            bundle.lsi_map_cache[k] = mean_average_precision(
                results, bundle.qrels
            )

        map_score = float(bundle.lsi_map_cache[k])

        return {
            "dataset": dataset,
            "k": k,
            "map": map_score,
            "singular_values": bundle.scree_singular_values.tolist(),
            "performance": [
                {"k": k, "map": map_score}
            ],
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))