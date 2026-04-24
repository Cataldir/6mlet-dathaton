# ADR-003: Agente ReAct com Tools de Domínio Financeiro

**Status**: Aceita
**Data**: 2026-04-24
**Decisores**: Grupo XX

## Contexto

A Etapa 2 exige agente funcional com ≥ 3 tools relevantes ao domínio.

## Decisão

Implementar padrão **ReAct** (Yao et al., 2023) com 3 tools:

1. `stock_lookup` — Dados recentes via Yahoo Finance
2. `technical_analysis` — Indicadores técnicos (SMA, RSI, volatilidade)
3. `price_prediction` — Predição LSTM do modelo treinado

### Justificativa

- ReAct combina raciocínio e ação em ciclos Thought-Action-Observation.
- LangChain fornece framework maduro para agentes com Qwen.
- Tools são específicas ao domínio financeiro, alinhadas ao problema de negócio.

## Alternativas Consideradas

| Alternativa | Razão de descarte |
|---|---|
| Function calling nativo | Qwen 0.5B não suporta function calling reliably |
| Plan-and-execute | Complexidade excessiva para 3 tools |
| Agente sem tools | Não atende requisito mínimo do Datathon |

## Consequências

- (+) Demonstra competência em agentes LLM (Fase 05)
- (+) Extensível — novas tools podem ser adicionadas facilmente
- (-) Qwen 0.5B pode falhar no parsing de ações complexas
- (-) Depende de acesso à rede para Yahoo Finance
