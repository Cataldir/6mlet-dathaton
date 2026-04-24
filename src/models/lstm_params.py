"""lstm_params.py

Parâmetros validados para construção de modelos LSTM.
Usa Pydantic para garantir contratos de dados.

Design Pattern: nenhum GoF — dataclass de configuração com validação.
"""
from pydantic import BaseModel, Field


class LSTMParams(BaseModel):
    """Hiperparâmetros para o modelo LSTM.

    Attributes:
        input_size: Dimensão de entrada (número de features).
        hidden_size: Dimensão do hidden state.
        num_layers: Número de camadas LSTM empilhadas.
        output_size: Dimensão de saída (1 para regressão de preço).
        batch_first: Se True, input tem shape (batch, seq, feature).
        dropout: Taxa de dropout entre camadas LSTM.
    """

    input_size: int = Field(ge=1, description="Número de features de entrada")
    hidden_size: int = Field(default=64, ge=1)
    num_layers: int = Field(default=2, ge=1)
    output_size: int = Field(default=1, ge=1)
    batch_first: bool = Field(default=True)
    dropout: float = Field(default=0.2, ge=0.0, le=1.0)
