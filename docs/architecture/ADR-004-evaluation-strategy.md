# ADR-004: Estratégia de Avaliação — RAGAS + LLM-as-Judge

**Status**: Aceita
**Data**: 2026-04-24
**Decisores**: Grupo XX

## Contexto

A Etapa 3 exige avaliação de qualidade com RAGAS (4 métricas) e
LLM-as-judge (≥ 3 critérios).

## Decisão

### RAGAS (4 métricas obrigatórias)
1. **Faithfulness** — Resposta é fiel ao contexto recuperado?
2. **Answer Relevancy** — Resposta é relevante à pergunta?
3. **Context Precision** — Contextos recuperados são precisos?
4. **Context Recall** — Contextos cobrem o ground truth?

### LLM-as-Judge (3 critérios)
1. **Precisão técnica** — Informações financeiras corretas?
2. **Relevância** — Resposta aborda a pergunta diretamente?
3. **Adequação ao negócio** — Útil para decisões de investimento?

### Golden Set
- ≥ 20 pares (query, expected_answer, contexts)
- Domínio: análise de ações, predições, indicadores técnicos
- Formato: JSON em `data/golden_set/golden_set.json`

## Consequências

- (+) Cobertura completa dos critérios do Datathon
- (+) Critério de negócio diferencia da avaliação genérica
- (-) RAGAS requer OpenAI API por padrão (pode ser adaptado para Qwen)
- (-) Golden set de 20 pares é mínimo, não estatisticamente robusto
