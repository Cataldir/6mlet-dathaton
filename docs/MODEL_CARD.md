# Model Card — LSTM Stock Price Prediction

## Informações do Modelo

| Campo | Valor |
|---|---|
| **Nome** | LSTM Stock Price Predictor |
| **Versão** | 0.1.0 |
| **Tipo** | Regressão (séries temporais) |
| **Framework** | PyTorch |
| **Autores** | Grupo XX — FIAP Pós-Tech MLET |
| **Data de Treinamento** | 2026-04-XX |
| **Licença** | MIT |

## Descrição

Modelo LSTM (Long Short-Term Memory) para previsão de preços de fechamento
de ações. Utiliza dados OHLCV + indicadores técnicos derivados como features.

## Uso Pretendido

- **Objetivo**: Previsão do preço de fechamento do próximo dia (t+1)
- **Público-alvo**: Analistas financeiros, sistemas de apoio à decisão
- **Cenários de uso**: Backtesting de estratégias, alertas de mercado
- **NÃO usar para**: Trading automatizado em produção sem supervisão humana

## Dados de Treinamento

- **Fonte**: Yahoo Finance (`yfinance`)
- **Tickers**: Configurável (padrão: AAPL)
- **Período**: 2 anos de dados históricos
- **Features (11)**:
  - OHLCV: Open, High, Low, Close, Volume
  - Derivadas: returns, volatility_20d, sma_20, sma_50, price_range, rsi_14
- **Split**: 80% treino / 20% teste (temporal, sem shuffle)

## Arquitetura

```
Input (seq_len=30, features=11)
  → LSTM (hidden_size=64, num_layers=2, dropout=0.2)
  → Linear (64 → 1)
  → Output (preço previsto)
```

## Métricas de Desempenho

| Métrica | Valor | Threshold |
|---|---|---|
| MAE | A preencher | ≤ 2.0 |
| RMSE | A preencher | ≤ 3.0 |
| σ_error_mean | A preencher | ≤ 0.5 |
| pct_within_0.5σ | A preencher | ≥ 70% |

## Métrica de Negócio

**Erro em desvios-padrão (σ)**: O erro absoluto de cada predição é dividido
pelo desvio-padrão do preço observado nos últimos 30 dias. A tolerância
de negócio é **0.5σ** — predições com erro acima deste threshold são
consideradas inaceitáveis para decisões operacionais.

## Limitações

1. **Não prevê eventos extremos**: Black swans, earnings surprises
2. **Dados limitados**: Apenas OHLCV + indicadores técnicos (sem fundamentos)
3. **Horizonte curto**: Otimizado para t+1, não para semanas/meses
4. **Overfitting**: Risco em períodos de baixa volatilidade

## Viés e Fairness

- **Viés geográfico**: Treinado com dados de mercado dos EUA
- **Viés temporal**: Performance pode degradar em regimes de mercado diferentes
- **Mitigação**: Drift detection via PSI (Evidently) com retrain automático

## Considerações Éticas

- Previsões de mercado NÃO são garantia de resultado financeiro
- Deve ser usado como **ferramenta auxiliar**, nunca como decisor único
- Não deve ser comercializado como "sistema garantido de lucro"

## Rastreabilidade

- **MLflow run_id**: A preencher
- **Git SHA**: A preencher
- **Dados de treino (DVC)**: A preencher
