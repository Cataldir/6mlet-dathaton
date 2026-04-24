"""app.py

Entry point FastAPI — endpoints de treinamento, inferência LSTM,
agente LLM e monitoramento.

Adaptado do repositório de referência productization (FIAP/Pos_Tech_MLET).
"""
import logging
import os
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, generate_latest

from src.models.lstm_factory import LSTMFactory
from src.models.lstm_params import LSTMParams
from src.models.train import compute_sigma_metric, train_and_log
from src.monitoring.metrics import (
    INFERENCE_LATENCY,
    PREDICTION_ERRORS,
    REQUEST_COUNT,
)
from src.security.guardrails import InputGuardrail, OutputGuardrail
from src.serving.schemas import (
    AgentRequest,
    AgentResponse,
    ErrorMessage,
    InferRequest,
    SuccessMessage,
    TrainingParams,
)

logger = logging.getLogger(__name__)

tags_metadata = [
    {"name": "Treinamento", "description": "Endpoints de treinamento de modelos LSTM."},
    {"name": "Inferência", "description": "Predição em tempo real com modelos LSTM."},
    {"name": "Agente", "description": "Agente ReAct com LLM Qwen quantizado."},
    {"name": "Monitoramento", "description": "Métricas, drift e quality gates."},
    {"name": "Configuração", "description": "Health, readiness e startup probes."},
]

app = FastAPI(
    title="Datathon Fase 05 — Stock Price Prediction",
    version="0.1.0",
    description="LSTM + Agente LLM (Qwen) para previsão de preços de ações",
    openapi_tags=tags_metadata,
    openapi_url="/api/v1/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("CORS_ORIGINS", "*")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Estado global
_EXECUTOR = ProcessPoolExecutor(max_workers=1)
_ACTIVE_JOBS: set[Future] = set()
_MODEL_CACHE: dict[str, Any] = {}
_QUALITY_STATE: dict[str, deque] = {
    "y_true": deque(maxlen=1000),
    "y_pred_new": deque(maxlen=1000),
    "y_pred_old": deque(maxlen=1000),
}
_QUALITY_LOCK = Lock()
_INPUT_GUARD = InputGuardrail()


def _get_model_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "models" / ".models"


def _resolve_model_path(strategy: str | None = None) -> Path:
    model_dir = _get_model_dir()
    model_dir.mkdir(parents=True, exist_ok=True)

    if strategy:
        path = model_dir / f"{strategy}.pt"
        if not path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Artefato para estratégia '{strategy}' não encontrado.",
            )
        return path

    model_paths = list(model_dir.glob("*.pt"))
    if not model_paths:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Nenhum modelo treinado. Execute /train antes de /infer.",
        )
    return max(model_paths, key=lambda p: p.stat().st_mtime)


def _load_model(model_path: Path) -> tuple[torch.nn.Module, dict, dict]:
    mtime = model_path.stat().st_mtime
    if (
        _MODEL_CACHE.get("path") == str(model_path)
        and _MODEL_CACHE.get("mtime") == mtime
        and _MODEL_CACHE.get("model") is not None
    ):
        return _MODEL_CACHE["model"], _MODEL_CACHE["lstm_params"], _MODEL_CACHE["training_params"]

    artifact = torch.load(model_path, map_location="cpu", weights_only=False)

    state_dict = artifact["state_dict"]
    layer_config = artifact["layer_config"]
    lstm_params_raw = artifact["lstm_params"]
    training_params = artifact.get("training_params", {})

    params = LSTMParams.model_validate(lstm_params_raw)
    factory = LSTMFactory(layer_config, params)
    model = factory.create()
    model.load_state_dict(state_dict)
    model.eval()

    _MODEL_CACHE.update({
        "path": str(model_path),
        "mtime": mtime,
        "model": model,
        "lstm_params": params.model_dump(),
        "training_params": training_params,
    })

    return model, params.model_dump(), training_params


# --- Error Handlers ---


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    body = ErrorMessage(
        type="Validation Error",
        title="Parâmetros inválidos.",
        detail={"invalid-params": list(exc.errors())},
    )
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=jsonable_encoder(body),
    )


# --- Health Probes ---


@app.get("/", tags=["Configuração"], summary="Liveness probe")
async def health_check() -> dict[str, str]:
    return {"status": "healthy"}


@app.get("/ready", tags=["Configuração"], summary="Readiness probe")
async def readiness() -> dict[str, str]:
    model_dir = _get_model_dir()
    has_model = any(model_dir.glob("*.pt")) if model_dir.exists() else False
    return {"status": "ready" if has_model else "no_model", "gpu": str(torch.cuda.is_available())}


@app.get("/startup", tags=["Configuração"], summary="Startup probe")
async def startup() -> dict[str, str]:
    return {"status": "started"}


# --- Training ---


@app.post("/train", tags=["Treinamento"], summary="Agendar treinamento LSTM")
async def train_model(params: TrainingParams) -> dict[str, str]:
    REQUEST_COUNT.labels(endpoint="/train").inc()

    future = _EXECUTOR.submit(
        train_and_log,
        tickers=params.tickers,
        period=params.period,
        seq_len=params.seq_len,
        num_epochs=params.num_epochs,
        learning_rate=params.learning_rate,
        batch_size=params.batch_size,
        layer_config=params.layer_config,
        lstm_params_dict=params.lstm_params,
    )
    _ACTIVE_JOBS.add(future)
    future.add_done_callback(_ACTIVE_JOBS.discard)

    return {"message": "Treinamento iniciado.", "status": "running"}


# --- Inference ---


@app.post("/infer", tags=["Inferência"], summary="Predição com modelo LSTM")
async def infer(data: InferRequest) -> dict[str, Any]:
    REQUEST_COUNT.labels(endpoint="/infer").inc()

    model_path = _resolve_model_path(data.strategy)
    model, lstm_params, training_params = _load_model(model_path)

    input_tensor = torch.tensor(data.sequence, dtype=torch.float32)
    if input_tensor.ndim != 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Sequência deve ter shape [seq_len, n_features].",
        )

    expected_input_size = lstm_params.get("input_size", 0)
    if input_tensor.shape[1] != expected_input_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"input_size: recebido {input_tensor.shape[1]}, esperado {expected_input_size}.",
        )

    with torch.inference_mode():
        output = model(input_tensor.unsqueeze(0))

    prediction = float(output.reshape(-1)[0].item())
    INFERENCE_LATENCY.labels(endpoint="/infer").observe(0)

    response: dict[str, Any] = {"prediction": prediction}

    if data.y_true is not None and data.y_pred_old is not None:
        with _QUALITY_LOCK:
            _QUALITY_STATE["y_true"].append(data.y_true)
            _QUALITY_STATE["y_pred_new"].append(prediction)
            _QUALITY_STATE["y_pred_old"].append(data.y_pred_old)

    return response


# --- Agent ---


@app.post("/agent", tags=["Agente"], summary="Consulta ao agente ReAct")
async def agent_query(data: AgentRequest) -> AgentResponse:
    REQUEST_COUNT.labels(endpoint="/agent").inc()

    is_valid, reason = _INPUT_GUARD.validate(data.query)
    if not is_valid:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=reason)

    # Lazy import para não carregar LLM se não necessário
    from src.agent.react_agent import create_datathon_agent
    from src.agent.tools import get_stock_tools

    tools = get_stock_tools()
    agent = create_datathon_agent(tools)
    result = agent.invoke({"input": data.query})

    return AgentResponse(
        answer=result.get("output", ""),
        tools_used=[],
        contexts=[],
    )


# --- Monitoring ---


@app.get("/metrics", tags=["Monitoramento"], summary="Métricas Prometheus")
async def prometheus_metrics() -> JSONResponse:
    return JSONResponse(content=generate_latest().decode(), media_type="text/plain")


@app.post("/evaluate_quality", tags=["Monitoramento"], summary="Avaliar qualidade do modelo")
async def evaluate_quality(data: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    from src.monitoring.drift import check_prediction_drift

    y_true = data.get("y_true")
    y_pred_old = data.get("y_pred_old")

    if y_true is None or y_pred_old is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Campos 'y_true' e 'y_pred_old' obrigatórios.",
        )

    y_pred_new = list(_QUALITY_STATE["y_pred_new"])
    if not y_pred_new:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Sem predições acumuladas. Faça chamadas /infer antes.",
        )

    sigma_metrics = compute_sigma_metric(
        np.array(y_true), np.array(y_pred_new[: len(y_true)])
    )

    return {"quality_monitoring": sigma_metrics}
