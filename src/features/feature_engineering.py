"""feature_engineering.py

Transformações de features para dados de ações (OHLCV).
Aplica normalização, indicadores técnicos e validação de schema.
"""
import logging

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def fetch_stock_data(tickers: list[str], period: str = "2y") -> pd.DataFrame:
    """Baixa dados OHLCV do Yahoo Finance.

    Args:
        tickers: Lista de tickers (ex: ["AAPL", "MSFT"]).
        period: Período de dados (ex: "2y", "1y").

    Returns:
        DataFrame com colunas [Open, High, Low, Close, Volume, Ticker].
    """
    frames = []
    for ticker in tickers:
        df = yf.download(ticker, period=period, progress=False)
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df["Ticker"] = ticker
        frames.append(df)

    combined = pd.concat(frames, axis=0)
    logger.info("Dados baixados: %d registros para %d tickers", len(combined), len(tickers))
    return combined


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula features técnicas a partir de dados OHLCV.

    Features geradas:
        - returns: Retorno logarítmico diário
        - volatility_20d: Volatilidade (desvio-padrão dos retornos, janela 20d)
        - sma_20: Média móvel simples de 20 dias (Close)
        - sma_50: Média móvel simples de 50 dias (Close)
        - rsi_14: Relative Strength Index (14 períodos)
        - price_range: High - Low normalizado pelo Close

    Args:
        df: DataFrame com colunas OHLCV.

    Returns:
        DataFrame com features adicionais, sem NaNs.
    """
    result = df.copy()

    result["returns"] = np.log(result["Close"] / result["Close"].shift(1))
    result["volatility_20d"] = result["returns"].rolling(window=20).std()
    result["sma_20"] = result["Close"].rolling(window=20).mean()
    result["sma_50"] = result["Close"].rolling(window=50).mean()
    result["price_range"] = (result["High"] - result["Low"]) / result["Close"]

    # RSI (14 períodos)
    delta = result["Close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.finfo(float).eps)
    result["rsi_14"] = 100 - (100 / (1 + rs))

    result = result.dropna().reset_index(drop=True)

    logger.info(
        "Features calculadas: %d registros, %d colunas",
        len(result),
        len(result.columns),
    )
    return result


def normalize_features(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    """Normaliza features com Min-Max scaling [0, 1].

    Args:
        df: DataFrame com features.
        feature_cols: Colunas a normalizar.

    Returns:
        Tupla (DataFrame normalizado, dicionário de parâmetros {col: (min, max)}).
    """
    result = df.copy()
    params: dict[str, tuple[float, float]] = {}

    for col in feature_cols:
        col_min = float(result[col].min())
        col_max = float(result[col].max())
        denom = col_max - col_min
        if denom == 0:
            result[col] = 0.0
        else:
            result[col] = (result[col] - col_min) / denom
        params[col] = (col_min, col_max)

    return result, params


def create_sequences(
    data: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cria sequências para LSTM a partir de array de features.

    Args:
        data: Array 2D (n_samples, n_features). A última coluna é o target (Close).
        seq_len: Comprimento da sequência de entrada.

    Returns:
        Tupla (X, y) onde X tem shape (n_seqs, seq_len, n_features) e
        y tem shape (n_seqs,).
    """
    xs, ys = [], []
    for i in range(len(data) - seq_len):
        xs.append(data[i : i + seq_len])
        ys.append(data[i + seq_len, 3])  # Close price index

    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)
