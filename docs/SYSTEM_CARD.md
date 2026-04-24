# System Card — Datathon Fase 05

## Visão Geral do Sistema

| Campo | Valor |
|---|---|
| **Nome** | Datathon Stock Analysis Platform |
| **Versão** | 0.1.0 |
| **Finalidade** | Previsão de preços + análise com agente LLM |
| **Autores** | Grupo XX — FIAP Pós-Tech MLET |

## Componentes

### 1. Pipeline de Dados (Etapa 1)
- **Fonte**: Yahoo Finance (yfinance)
- **Versionamento**: DVC
- **Features**: 11 (OHLCV + 6 indicadores técnicos)
- **Validação**: Pandera schema contracts

### 2. Modelo LSTM (Etapa 1)
- **Arquitetura**: LSTM + Linear (Factory Method pattern)
- **Tracking**: MLflow com tags padronizadas
- **Métricas**: MAE, RMSE, σ_error, pct_within_0.5σ
- Ver: [MODEL_CARD.md](MODEL_CARD.md)

### 3. LLM (Etapa 2)
- **Modelo**: Qwen 2.5-0.5B-Instruct
- **Quantização**: INT4 (NF4) via bitsandbytes
- **Serving**: FastAPI endpoint `/agent`
- **VRAM**: ~300MB (quantizado)

### 4. Agente ReAct (Etapa 2)
- **Framework**: LangChain
- **Tools (3)**:
  1. `stock_lookup` — Dados de mercado
  2. `technical_analysis` — Indicadores técnicos
  3. `price_prediction` — Predição LSTM
- **RAG**: ChromaDB + sentence-transformers

### 5. Avaliação (Etapa 3)
- **RAGAS**: 4 métricas (faithfulness, relevancy, precision, recall)
- **LLM-as-judge**: 3 critérios (precisão, relevância, adequação ao negócio)
- **Golden Set**: 20 pares em `data/golden_set/`

### 6. Observabilidade (Etapa 3)
- **Métricas**: Prometheus (latência, throughput, erros, σ_error)
- **Dashboard**: Grafana
- **Drift**: Evidently (PSI threshold: warning=0.1, critical=0.2)
- **Telemetria LLM**: Contadores de tokens, latência de geração

### 7. Segurança (Etapa 4)
- **Guardrails**: Input (prompt injection) + Output (PII)
- **PII**: Presidio (CPF, telefone BR, email, cartão)
- **OWASP**: 5+ ameaças mapeadas — ver [OWASP_MAPPING.md](OWASP_MAPPING.md)
- **Red Team**: 5+ cenários — ver [RED_TEAM_REPORT.md](RED_TEAM_REPORT.md)

## Fluxo de Dados

```
Yahoo Finance → DVC → Feature Engineering → LSTM Training (MLflow)
                                          ↓
User Query → InputGuardrail → Agent (ReAct + Qwen INT4)
                                  ↓          ↓
                             RAG (ChromaDB)  Tools (3)
                                  ↓
                            OutputGuardrail → Response
                                  ↓
                            Prometheus/Grafana + Evidently Drift
```

## Requisitos Não-Funcionais

| Requisito | Alvo |
|---|---|
| Latência de inferência LSTM | < 50ms |
| Latência de geração LLM | < 2s |
| Disponibilidade | 99% (ambiente local) |
| Cobertura de testes | ≥ 60% |
| Predições dentro de 0.5σ | ≥ 70% |

## Conformidade

- **LGPD**: Plano em [LGPD_PLAN.md](LGPD_PLAN.md)
- **OWASP LLM Top 10**: Mapeamento em [OWASP_MAPPING.md](OWASP_MAPPING.md)
- **Fairness**: Análise de viés temporal e geográfico
- **Explicabilidade**: Feature importance via SHAP (a implementar)
