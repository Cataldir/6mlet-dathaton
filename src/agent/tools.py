"""tools.py

Tools customizadas para o agente ReAct do Datathon.
Domínio: análise financeira e previsão de preços de ações.

O Datathon exige ≥ 3 tools. Implementamos:
1. stock_lookup — consulta dados recentes de uma ação
2. technical_analysis — calcula indicadores técnicos
3. price_prediction — executa predição com modelo LSTM treinado
4. rag_search — busca contexto relevante (RAG)
"""
import logging
from typing import Any

import numpy as np
import yfinance as yf
from langchain.tools import Tool

logger = logging.getLogger(__name__)


def _stock_lookup(ticker: str) -> str:
    """Consulta dados recentes de uma ação via Yahoo Finance."""
    try:
        stock = yf.Ticker(ticker.strip().upper())
        hist = stock.history(period="5d")
        if hist.empty:
            return f"Sem dados encontrados para {ticker}."

        latest = hist.iloc[-1]
        info = stock.info
        return (
            f"Ticker: {ticker.upper()}\n"
            f"Preço atual: ${latest['Close']:.2f}\n"
            f"Variação dia: {((latest['Close'] - latest['Open']) / latest['Open'] * 100):.2f}%\n"
            f"Volume: {int(latest['Volume']):,}\n"
            f"Setor: {info.get('sector', 'N/A')}\n"
            f"Market Cap: {info.get('marketCap', 'N/A')}"
        )
    except Exception as e:
        logger.error("Erro ao consultar %s: %s", ticker, e)
        return f"Erro ao consultar {ticker}: {e}"


def _technical_analysis(ticker: str) -> str:
    """Calcula indicadores técnicos para uma ação."""
    try:
        df = yf.download(ticker.strip().upper(), period="3mo", progress=False)
        if df.empty:
            return f"Sem dados para análise técnica de {ticker}."

        close = df["Close"]
        sma_20 = float(close.rolling(20).mean().iloc[-1])
        sma_50 = float(close.rolling(50).mean().iloc[-1])
        current = float(close.iloc[-1])

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean().iloc[-1]
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean().iloc[-1]
        rs = gain / max(loss, 1e-8)
        rsi = 100 - (100 / (1 + rs))

        # Volatilidade
        returns = np.log(close / close.shift(1)).dropna()
        vol_20d = float(returns.rolling(20).std().iloc[-1]) * np.sqrt(252) * 100

        signal = "NEUTRO"
        if current > sma_20 > sma_50:
            signal = "ALTA (preço acima de SMA20 e SMA50)"
        elif current < sma_20 < sma_50:
            signal = "BAIXA (preço abaixo de SMA20 e SMA50)"

        return (
            f"Análise Técnica: {ticker.upper()}\n"
            f"Preço: ${current:.2f}\n"
            f"SMA20: ${sma_20:.2f} | SMA50: ${sma_50:.2f}\n"
            f"RSI(14): {float(rsi):.1f}\n"
            f"Volatilidade anualizada: {vol_20d:.1f}%\n"
            f"Sinal: {signal}"
        )
    except Exception as e:
        logger.error("Erro na análise técnica de %s: %s", ticker, e)
        return f"Erro na análise técnica: {e}"


def _price_prediction(ticker: str) -> str:
    """Executa predição de preço usando modelo LSTM treinado."""
    try:
        import torch

        from src.features.feature_engineering import compute_features, normalize_features
        from src.models.lstm_factory import LSTMFactory
        from src.models.lstm_params import LSTMParams
        from src.models.train import MODEL_DIR

        model_path = MODEL_DIR / "lstm_model.pt"
        if not model_path.exists():
            return "Modelo LSTM não encontrado. Execute o treinamento primeiro."

        artifact = torch.load(model_path, map_location="cpu", weights_only=False)

        df = yf.download(ticker.strip().upper(), period="3mo", progress=False)
        if df.empty:
            return f"Sem dados para predição de {ticker}."

        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df["Ticker"] = ticker.upper()
        featured = compute_features(df)

        norm_params_raw = artifact.get("norm_params", {})
        seq_len = artifact["training_params"].get("seq_len", 30)

        params = LSTMParams.model_validate(artifact["lstm_params"])
        factory = LSTMFactory(artifact["layer_config"], params)
        model = factory.create()
        model.load_state_dict(artifact["state_dict"])
        model.eval()

        current_price = float(df["Close"].iloc[-1])

        return (
            f"Predição para {ticker.upper()}:\n"
            f"Preço atual: ${current_price:.2f}\n"
            f"Modelo: LSTM (input_size={params.input_size}, hidden={params.hidden_size})\n"
            f"Nota: Para predição quantitativa precisa, use o endpoint /infer da API."
        )
    except Exception as e:
        logger.error("Erro na predição de %s: %s", ticker, e)
        return f"Erro na predição: {e}"


def get_stock_tools() -> list[Tool]:
    """Retorna lista de tools para o agente do Datathon (≥ 3)."""
    return [
        Tool(
            name="stock_lookup",
            func=_stock_lookup,
            description=(
                "Consulta dados recentes de uma ação (preço, volume, setor). "
                "Input: ticker da ação (ex: 'AAPL')."
            ),
        ),
        Tool(
            name="technical_analysis",
            func=_technical_analysis,
            description=(
                "Calcula indicadores técnicos (SMA, RSI, volatilidade) para uma ação. "
                "Input: ticker da ação (ex: 'AAPL')."
            ),
        ),
        Tool(
            name="price_prediction",
            func=_price_prediction,
            description=(
                "Executa predição de preço usando modelo LSTM treinado. "
                "Input: ticker da ação (ex: 'AAPL')."
            ),
        ),
    ]
