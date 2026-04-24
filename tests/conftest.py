"""Fixtures compartilhados para testes."""
import numpy as np
import pandas as pd
import pytest
import torch


@pytest.fixture
def sample_ohlcv_data() -> pd.DataFrame:
    """Dados OHLCV sintéticos para testes (nunca dados reais)."""
    np.random.seed(42)
    n = 100
    base_price = 150.0
    prices = base_price + np.cumsum(np.random.randn(n) * 2)

    return pd.DataFrame({
        "Open": prices + np.random.randn(n) * 0.5,
        "High": prices + np.abs(np.random.randn(n)) * 2,
        "Low": prices - np.abs(np.random.randn(n)) * 2,
        "Close": prices,
        "Volume": np.random.randint(1_000_000, 50_000_000, size=n).astype(float),
        "Ticker": "TEST",
    })


@pytest.fixture
def sample_sequences() -> tuple[np.ndarray, np.ndarray]:
    """Sequências sintéticas para testes de modelo."""
    np.random.seed(42)
    n_samples, seq_len, n_features = 50, 30, 5
    X = np.random.randn(n_samples, seq_len, n_features).astype(np.float32)
    y = np.random.randn(n_samples).astype(np.float32)
    return X, y


@pytest.fixture
def lstm_layer_config() -> dict[str, str]:
    """Configuração de camadas padrão."""
    return {"lstm1": "LSTM", "linear1": "Linear"}


@pytest.fixture
def golden_set_data() -> list[dict]:
    """Golden set mínimo para testes de avaliação."""
    return [
        {
            "query": "Qual o preço atual da AAPL?",
            "expected_answer": "O preço atual da AAPL é $185.50.",
            "contexts": ["AAPL fechou a $185.50 no último pregão."],
        },
        {
            "query": "A MSFT está em tendência de alta?",
            "expected_answer": "Sim, a MSFT está acima da SMA20 e SMA50.",
            "contexts": ["MSFT: preço $420, SMA20=$415, SMA50=$408."],
        },
    ]
