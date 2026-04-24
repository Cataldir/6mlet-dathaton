"""Testes de feature engineering — schema contracts."""
import numpy as np
import pandas as pd
import pytest

from src.features.feature_engineering import (
    compute_features,
    create_sequences,
    normalize_features,
)


def test_compute_features_adds_columns(sample_ohlcv_data: pd.DataFrame) -> None:
    """Features de saída devem incluir indicadores técnicos."""
    result = compute_features(sample_ohlcv_data)
    expected_cols = {"returns", "volatility_20d", "sma_20", "sma_50", "price_range", "rsi_14"}
    assert expected_cols.issubset(set(result.columns))


def test_compute_features_no_nulls(sample_ohlcv_data: pd.DataFrame) -> None:
    """Nenhuma feature pode ter null após transformação."""
    result = compute_features(sample_ohlcv_data)
    assert result.isnull().sum().sum() == 0


def test_compute_features_preserves_rows_approx(sample_ohlcv_data: pd.DataFrame) -> None:
    """Número de registros reduzido apenas pelo dropna do rolling."""
    result = compute_features(sample_ohlcv_data)
    assert len(result) > 0
    assert len(result) <= len(sample_ohlcv_data)


def test_normalize_features_range(sample_ohlcv_data: pd.DataFrame) -> None:
    """Features normalizadas devem estar entre 0 e 1."""
    cols = ["Open", "High", "Low", "Close", "Volume"]
    norm_df, params = normalize_features(sample_ohlcv_data, cols)

    for col in cols:
        assert norm_df[col].min() >= 0.0 - 1e-6
        assert norm_df[col].max() <= 1.0 + 1e-6


def test_normalize_features_returns_params(sample_ohlcv_data: pd.DataFrame) -> None:
    """Parâmetros de normalização devem ser retornados."""
    cols = ["Close"]
    _, params = normalize_features(sample_ohlcv_data, cols)
    assert "Close" in params
    assert len(params["Close"]) == 2


def test_create_sequences_shapes() -> None:
    """Sequências devem ter shapes corretas."""
    data = np.random.randn(100, 5).astype(np.float32)
    seq_len = 30

    X, y = create_sequences(data, seq_len)

    assert X.shape == (70, 30, 5)
    assert y.shape == (70,)


def test_create_sequences_target_is_close() -> None:
    """Target deve ser a coluna Close (índice 3)."""
    data = np.zeros((50, 5), dtype=np.float32)
    data[:, 3] = np.arange(50)  # Close = 0, 1, 2, ...

    X, y = create_sequences(data, seq_len=10)
    assert y[0] == 10.0  # Primeiro target = valor no index 10
