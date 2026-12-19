import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from admet.scoring import load_models, score_smiles

MODEL_PATH = os.getenv("MODEL_PATH", "models/admet_models.joblib")
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["models"] = load_models(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(title="ADMET Screening API", version="1.0.0", lifespan=lifespan)
Instrumentator().instrument(app).expose(app)   # adds /metrics for Prometheus


class PredictRequest(BaseModel):
    smiles: list[str] = Field(..., min_length=1, max_length=1000)


@app.get("/health")
def health():
    return {"status": "ok", "endpoints": list(state["models"].keys())}


@app.post("/predict")
def predict(req: PredictRequest):
    df = score_smiles(req.smiles, state["models"])
    return {"count": len(df), "results": json.loads(df.to_json(orient="records"))}