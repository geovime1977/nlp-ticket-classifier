"""
API FastAPI para o classificador Eixo Estratégico.

Subir:
    .venv/bin/uvicorn api_eixo:app --host 127.0.0.1 --port 8766
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
import joblib
import numpy as np
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "modelo_eixo.joblib")

app = FastAPI(
    title="Classificador Eixo Estratégico",
    description="Roteamento de tickets WhatsApp para as 10 categorias da Eixo",
    version="1.0.0",
)

try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    model = None


class TicketIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class RankingItem(BaseModel):
    categoria: str
    confianca: float


class ClassificationOut(BaseModel):
    categoria: str
    confianca: float
    ranking: list[RankingItem]
    revisar_humano: bool


@app.get("/health")
def health():
    if model is None:
        return {"status": "no_model", "msg": f"Rode eixo_classificar.py para gerar {MODEL_PATH}"}
    return {
        "status": "ok",
        "n_categorias": len(model.classes_),
        "categorias": sorted(model.classes_.tolist()),
    }


@app.post("/classificar", response_model=ClassificationOut)
def classificar(ticket: TicketIn):
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    probas = model.predict_proba([ticket.text])[0]
    classes = model.classes_
    idx = np.argsort(probas)[::-1]
    ranking = [
        RankingItem(categoria=str(classes[i]), confianca=float(probas[i]))
        for i in idx
    ]
    top_conf = float(probas[idx[0]])
    return ClassificationOut(
        categoria=str(classes[idx[0]]),
        confianca=top_conf,
        ranking=ranking,
        revisar_humano=top_conf < 0.5,
    )


@app.get("/", include_in_schema=False)
def inicio():
    """A API não tem tela própria: a raiz leva à página de testes."""
    return RedirectResponse("/docs")
