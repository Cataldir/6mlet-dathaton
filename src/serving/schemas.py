"""schemas.py

Contratos de request/response para a API FastAPI.
Usa Pydantic v2 para validação estrita.
"""
from pydantic import BaseModel, Field


class TrainingParams(BaseModel):
    """Parâmetros para agendamento de treinamento."""

    tickers: list[str] = Field(min_length=1, description="Lista de tickers")
    period: str = Field(default="2y", description="Período de dados")
    seq_len: int = Field(default=30, ge=5, description="Comprimento da sequência")
    num_epochs: int = Field(default=50, ge=1, description="Épocas de treinamento")
    learning_rate: float = Field(default=0.001, gt=0, description="Taxa de aprendizado")
    batch_size: int = Field(default=32, ge=1, description="Tamanho do batch")
    layer_config: dict[str, str] | None = Field(default=None, description="Config de camadas")
    lstm_params: dict | None = Field(default=None, description="Override de params LSTM")


class InferRequest(BaseModel):
    """Requisição de inferência LSTM."""

    strategy: str | None = Field(default=None, description="Nome da estratégia de treinamento")
    sequence: list[list[float]] = Field(description="Sequência de entrada (seq_len x n_features)")
    y_true: float | None = Field(default=None, description="Valor real para quality monitoring")
    y_pred_old: float | None = Field(default=None, description="Predição do champion model")


class AgentRequest(BaseModel):
    """Requisição para o agente ReAct."""

    query: str = Field(min_length=1, max_length=4096, description="Pergunta do usuário")
    include_rag: bool = Field(default=True, description="Incluir contexto RAG")


class AgentResponse(BaseModel):
    """Resposta do agente ReAct."""

    answer: str
    tools_used: list[str] = Field(default_factory=list)
    contexts: list[str] = Field(default_factory=list)


class SuccessMessage(BaseModel):
    """Resposta de sucesso genérica."""

    success: bool = True
    message: str
    data: dict | None = None


class ErrorMessage(BaseModel):
    """Resposta de erro padronizada."""

    success: bool = False
    type: str
    title: str
    detail: dict | list | str
