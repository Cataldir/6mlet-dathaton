"""train.py

Pipeline de treinamento com MLflow tracking padronizado.
Implementa treino LSTM e registro de artefatos conforme
o esquema obrigatório de metadata do Datathon.

Design Pattern: Strategy — a escolha de modelo (LSTM, MLP, Ridge)
é parametrizável sem alterar o pipeline de treino.
"""
import logging
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.data import prepare_data
from src.models.lstm_factory import LSTMFactory
from src.models.lstm_params import LSTMParams

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent / ".models"
MODEL_DIR.mkdir(exist_ok=True)


def compute_sigma_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    window: int = 30,
) -> dict[str, float]:
    """Calcula a métrica de negócio: erro em desvios-padrão.

    A tolerância de negócio é 0.5σ — erros acima desse threshold
    são considerados inaceitáveis para decisões de trading.

    Args:
        y_true: Valores reais de preço.
        y_pred: Valores preditos.
        window: Janela para cálculo do desvio-padrão.

    Returns:
        Dicionário com sigma_error_mean, sigma_error_max e
        pct_within_tolerance.
    """
    errors = np.abs(y_true - y_pred)

    if len(y_true) < window:
        sigma = float(np.std(y_true))
    else:
        sigma = float(np.std(y_true[-window:]))

    sigma = max(sigma, 1e-8)
    sigma_errors = errors / sigma

    return {
        "sigma_error_mean": float(np.mean(sigma_errors)),
        "sigma_error_max": float(np.max(sigma_errors)),
        "pct_within_tolerance": float(np.mean(sigma_errors <= 0.5) * 100),
        "sigma_value": sigma,
    }


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Executa uma época de treinamento.

    Returns:
        Loss médio da época.
    """
    model.train()
    total_loss = 0.0
    n_batches = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device).unsqueeze(1)

        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Avalia modelo e retorna predições e ground truth.

    Returns:
        Tupla (y_true, y_pred) como arrays numpy.
    """
    model.eval()
    all_preds, all_targets = [], []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        output = model(X_batch)
        all_preds.append(output.cpu().numpy().flatten())
        all_targets.append(y_batch.numpy().flatten())

    return np.concatenate(all_targets), np.concatenate(all_preds)


def train_and_log(
    tickers: list[str],
    period: str = "2y",
    seq_len: int = 30,
    num_epochs: int = 50,
    learning_rate: float = 0.001,
    batch_size: int = 32,
    layer_config: dict[str, str] | None = None,
    lstm_params_dict: dict[str, Any] | None = None,
) -> str:
    """Treina modelo LSTM, loga tudo no MLflow, retorna run_id.

    Args:
        tickers: Ações para treino.
        period: Período de dados.
        seq_len: Comprimento da sequência.
        num_epochs: Épocas de treinamento.
        learning_rate: Taxa de aprendizado.
        batch_size: Tamanho do batch.
        layer_config: Configuração de camadas (Factory).
        lstm_params_dict: Parâmetros LSTM (override).

    Returns:
        run_id do experimento MLflow.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if layer_config is None:
        layer_config = {"lstm1": "LSTM", "linear1": "Linear"}

    train_loader, test_loader, norm_params = prepare_data(
        tickers, period, seq_len, batch_size
    )

    n_features = next(iter(train_loader))[0].shape[2]

    params = LSTMParams(
        input_size=n_features,
        **(lstm_params_dict or {}),
    )

    factory = LSTMFactory(layer_config, params)
    model = factory.create().to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    mlflow.set_experiment("datathon-fase05")

    with mlflow.start_run(run_name=f"lstm-{'-'.join(tickers)}") as run:
        # Parâmetros
        mlflow.log_params({
            "tickers": ",".join(tickers),
            "period": period,
            "seq_len": seq_len,
            "num_epochs": num_epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "n_features": n_features,
            "hidden_size": params.hidden_size,
            "num_layers": params.num_layers,
            "dropout": params.dropout,
            "device": str(device),
        })

        # Tags padronizadas (obrigatório)
        mlflow.set_tag("model_type", "regression")
        mlflow.set_tag("framework", "pytorch")
        mlflow.set_tag("owner", "grupo-XX")
        mlflow.set_tag("phase", "datathon-fase05")
        mlflow.set_tag("business_metric", "sigma_tolerance_0.5")

        # Treino
        for epoch in range(num_epochs):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                mlflow.log_metric("train_loss", train_loss, step=epoch)
                logger.info("Epoch %d/%d — loss: %.6f", epoch + 1, num_epochs, train_loss)

        # Avaliação
        y_true, y_pred = evaluate_model(model, test_loader, device)
        mae = float(np.mean(np.abs(y_true - y_pred)))
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

        sigma_metrics = compute_sigma_metric(y_true, y_pred)

        mlflow.log_metrics({
            "mae": mae,
            "rmse": rmse,
            **sigma_metrics,
        })

        # Salvar artefato
        artifact_path = MODEL_DIR / "lstm_model.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "layer_config": layer_config,
                "lstm_params": params.model_dump(),
                "training_params": {
                    "tickers": tickers,
                    "period": period,
                    "seq_len": seq_len,
                    "num_epochs": num_epochs,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                },
                "norm_params": {k: list(v) for k, v in norm_params.items()},
            },
            artifact_path,
        )

        mlflow.log_artifact(str(artifact_path))

        logger.info(
            "Treinamento concluído: MAE=%.4f, RMSE=%.4f, σ_error=%.4f, %%_within_0.5σ=%.1f%%",
            mae,
            rmse,
            sigma_metrics["sigma_error_mean"],
            sigma_metrics["pct_within_tolerance"],
        )

        return run.info.run_id


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_id = train_and_log(tickers=["AAPL"], period="2y", num_epochs=50)
    print(f"MLflow run_id: {run_id}")
