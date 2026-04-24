# ADR-001: LSTM para Previsão de Preços de Ações

**Status**: Aceita
**Data**: 2026-04-24
**Decisores**: Grupo XX

## Contexto

O Datathon Fase 05 exige um pipeline completo de ML para um problema de negócio real.
O problema escolhido é a previsão de preços de ações usando séries temporais.

## Decisão

Adotar **LSTM (Long Short-Term Memory)** como modelo principal, seguindo os padrões
**Factory Method** e **Strategy** do repositório de referência
[FIAP/Pos_Tech_MLET/productization](https://github.com/FIAP/Pos_Tech_MLET/tree/deep-learning/productization).

### Justificativa

1. **Adequação ao domínio**: LSTMs capturam dependências temporais longas em séries financeiras.
2. **Padrão Strategy**: Permite trocar estratégias de treinamento sem alterar o pipeline.
3. **Padrão Factory**: Configuração flexível de arquiteturas LSTM via `layer_config`.
4. **Baseline comparável**: Ridge Regression e MLP como baselines (SKLearn + PyTorch).

### Métrica de Negócio

- **Erro em desvios-padrão**: Tolerância de **0.5σ** do preço observado.
- Janela de cálculo do σ: últimos 30 dias.
- Aceite: ≥ 70% das predições dentro de 0.5σ.

## Alternativas Consideradas

| Alternativa | Razão de descarte |
|---|---|
| Transformer temporal | Complexidade excessiva para o prazo do Datathon |
| Prophet/ARIMA | Não atende requisito PyTorch da rubrica |
| XGBoost | Não captura dependências temporais longas |

## Consequências

- (+) Compatível com rubrica (PyTorch + MLflow obrigatórios)
- (+) Código reutilizável do repositório de referência
- (-) Requer GPU para treino eficiente
- (-) Sensível a hiperparâmetros
