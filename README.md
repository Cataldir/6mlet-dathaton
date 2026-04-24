# Datathon Fase 05 — Previsão de Preços de Ações com LSTM + Agente LLM

> **FIAP Pós-Tech MLET** | Grupo XX | Abril 2026

## Problema de Negócio

Previsão do preço de fechamento de ações usando redes **LSTM**, com tolerância
de erro de **0.5 desvios-padrão (σ)** do preço observado.

**Métrica de negócio**: ≥ 70% das predições dentro de 0.5σ.

## Arquitetura de Alto Nível

```mermaid
%%{init: {'theme':'base', 'themeVariables': {
  'primaryColor':'#FFB3BA',
  'primaryTextColor':'#000',
  'primaryBorderColor':'#FF8B94',
  'lineColor':'#BAE1FF',
  'secondaryColor':'#BAE1FF',
  'tertiaryColor':'#FFFFFF'
}}}%%
flowchart TD
    subgraph Etapa1["Etapa 1 — Dados + Baseline (Fases 01-02)"]
        A[Yahoo Finance<br/>via DVC] --> B[EDA<br/>Notebook Exploratório]
        B --> C[Feature Engineering<br/>11 Features + Schema Validation]
        C --> D[Baseline<br/>Ridge + MLP PyTorch]
        D --> E[LSTM Training<br/>Factory + Strategy Patterns]
        E --> F[MLflow Tracking<br/>Metrics + Params + σ Tolerance]
    end

    subgraph Etapa2["Etapa 2 — LLM + Agente (Fases 03-05)"]
        F --> G[Qwen 2.5-0.5B-Instruct<br/>INT4 Quantization]
        G --> H[Agente ReAct<br/>3 Tools]
        H --> I[RAG Pipeline<br/>ChromaDB + sentence-transformers]
        I --> J[API FastAPI<br/>Endpoints Documentados]
        J --> K[CI/CD<br/>GitHub Actions]
    end

    subgraph Etapa3["Etapa 3 — Avaliação + Observabilidade (Fases 03-05)"]
        J --> L[Golden Set<br/>20 pares]
        L --> M[RAGAS<br/>4 métricas]
        M --> N[LLM-as-judge<br/>3 critérios]
        J --> O[Prometheus + Grafana<br/>Dashboard]
        O --> P[Drift Detection<br/>Evidently PSI]
    end

    subgraph Etapa4["Etapa 4 — Segurança + Governança (Fases 04-05)"]
        J --> Q[Guardrails<br/>Input + Output]
        Q --> R[OWASP Top 10<br/>7 ameaças mapeadas]
        R --> S[Red Teaming<br/>7 cenários]
        S --> T[LGPD + Fairness]
        T --> U[System Card<br/>+ Model Card]
    end

    U --> V((Demo Day<br/>≤ 10 min + Q&A))

    style V fill:#4CAF50,color:#fff
    style K fill:#2196F3,color:#fff
    style O fill:#2196F3,color:#fff
```

## Início Rápido

### Pré-requisitos

- Python ≥ 3.11
- NVIDIA GPU com CUDA 12.x (recomendado)
- Docker + Docker Compose (para stack completa)

### 1. Configurar ambiente

```bash
git clone https://github.com/cataldir/6mlet-dathaton.git
cd 6mlet-dathaton

python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\Activate.ps1  # Windows

pip install -e ".[dev,test]"
cp .env.example .env
```

### 2. Treinar modelo

```bash
make train
# ou
python -m src.models.train
```

### 3. Iniciar API

```bash
make serve
# ou
uvicorn src.serving.app:app --reload --host 0.0.0.0 --port 8000
```

### 4. Usar endpoints

```bash
# Health check
curl http://localhost:8000/

# Treinar modelo via API
curl -X POST "http://localhost:8000/train" \
  -H "Content-Type: application/json" \
  -d '{"tickers": ["AAPL"], "period": "2y", "num_epochs": 50}'

# Consultar agente
curl -X POST http://localhost:8000/agent \
  -H "Content-Type: application/json" \
  -d '{"query": "Qual a tendência da AAPL?"}'
```

### 5. Rodar testes

```bash
make test
# ou
pytest tests/ -x --cov=src --cov-fail-under=60
```

### 6. Stack completa (Docker)

```bash
docker compose up --build
```

## Estrutura do Repositório

```
datathon-grupo-XX/
├── .github/workflows/ci.yml          # GitHub Actions: lint → test → build
├── configs/
│   ├── model_config.yaml              # Hiperparâmetros LSTM + LLM
│   ├── monitoring_config.yaml         # Thresholds de drift e alertas
│   └── prometheus.yml                 # Scrape config
├── data/
│   └── golden_set/golden_set.json     # ≥ 20 pares (query, expected, contexts)
├── docs/
│   ├── architecture/
│   │   ├── ADR-001-lstm-stock-prediction.md
│   │   ├── ADR-002-qwen-quantization.md
│   │   ├── ADR-003-react-agent.md
│   │   └── ADR-004-evaluation-strategy.md
│   ├── MODEL_CARD.md
│   ├── SYSTEM_CARD.md
│   ├── LGPD_PLAN.md
│   ├── OWASP_MAPPING.md
│   └── RED_TEAM_REPORT.md
├── evaluation/
│   ├── ragas_eval.py                  # RAGAS: 4 métricas
│   └── llm_judge.py                   # LLM-as-judge: 3 critérios
├── src/
│   ├── features/
│   │   └── feature_engineering.py     # 11 features técnicas
│   ├── models/
│   │   ├── baseline.py                # Ridge + MLP
│   │   ├── data.py                    # Pipeline de dados
│   │   ├── lstm_factory.py            # Factory Method pattern
│   │   ├── lstm_params.py             # Pydantic params
│   │   └── train.py                   # MLflow tracking + σ metric
│   ├── agent/
│   │   ├── react_agent.py             # Agente ReAct (LangChain)
│   │   ├── tools.py                   # 3 tools: lookup, analysis, prediction
│   │   └── rag_pipeline.py            # RAG: ChromaDB + embeddings
│   ├── serving/
│   │   ├── app.py                     # FastAPI endpoints
│   │   ├── llm_serving.py             # Qwen INT4 quantization
│   │   ├── schemas.py                 # Pydantic contracts
│   │   └── Dockerfile
│   ├── monitoring/
│   │   ├── drift.py                   # Evidently + PSI
│   │   └── metrics.py                 # Prometheus metrics
│   └── security/
│       ├── guardrails.py              # Input/output guardrails
│       └── pii_detection.py           # Presidio PII (BR)
├── tests/
│   ├── conftest.py                    # Fixtures
│   ├── test_features.py               # Schema contracts
│   ├── test_models.py                 # Factory + σ metric
│   ├── test_agent.py                  # Tools validation
│   ├── test_api.py                    # FastAPI TestClient
│   └── test_guardrails.py            # Security tests
├── docker-compose.yml                 # API + MLflow + Prometheus + Grafana
├── dvc.yaml                           # Pipeline DVC
├── pyproject.toml                     # Dependências
├── Makefile                           # Atalhos
└── README.md                          # ← Você está aqui
```

## Stack Tecnológica

| Componente | Tecnologia | Justificativa |
|---|---|---|
| Modelo | PyTorch LSTM | Séries temporais + rubrica |
| LLM | Qwen 2.5-0.5B-Instruct | Compacto, multilíngue, co-localiza com LSTM |
| Quantização | bitsandbytes INT4 (NF4) | ~300MB VRAM |
| Agente | LangChain ReAct | Framework maduro, 3 tools |
| RAG | ChromaDB + sentence-transformers | Lightweight, local |
| API | FastAPI | Async, auto-docs, Pydantic |
| Tracking | MLflow | Tags padronizadas, lineage |
| Avaliação | RAGAS + LLM-as-judge | 4 + 3 critérios |
| Drift | Evidently (PSI) | Warning 0.1, critical 0.2 |
| Segurança | Presidio + guardrails | LGPD + OWASP |
| Observabilidade | Prometheus + Grafana | Métricas e dashboards |
| CI/CD | GitHub Actions | Lint → test → build |
| Dados | DVC | Versionamento reprodutível |
| Container | Docker Compose | Stack completa local |

## Design Patterns

| Padrão | Aplicação | Referência |
|---|---|---|
| **Factory Method** | `LSTMFactory` — Criação flexível de modelos | [refactoring.guru](https://refactoring.guru/design-patterns/factory-method) |
| **Strategy** | Estratégias de treinamento intercambiáveis | [refactoring.guru](https://refactoring.guru/design-patterns/strategy) |
| **Template Method** | Pipeline de dados (fetch → feature → normalize → sequence) | [refactoring.guru](https://refactoring.guru/design-patterns/template-method) |

## Endpoints da API

| Método | Path | Tag | Descrição |
|---|---|---|---|
| GET | `/` | Configuração | Liveness probe |
| GET | `/ready` | Configuração | Readiness probe |
| GET | `/startup` | Configuração | Startup probe |
| POST | `/train` | Treinamento | Agendar treino LSTM assíncrono |
| POST | `/infer` | Inferência | Predição em tempo real |
| POST | `/agent` | Agente | Consulta ao agente ReAct |
| GET | `/metrics` | Monitoramento | Métricas Prometheus |
| POST | `/evaluate_quality` | Monitoramento | Quality gate |

## Documentação

- [Model Card](docs/MODEL_CARD.md) — Descrição, limitações e métricas do modelo LSTM
- [System Card](docs/SYSTEM_CARD.md) — Visão completa do sistema
- [LGPD Plan](docs/LGPD_PLAN.md) — Conformidade com Lei Geral de Proteção de Dados
- [OWASP Mapping](docs/OWASP_MAPPING.md) — 7 ameaças mapeadas e mitigadas
- [Red Team Report](docs/RED_TEAM_REPORT.md) — 7 cenários adversariais testados
- [ADR-001](docs/architecture/ADR-001-lstm-stock-prediction.md) — LSTM para previsão
- [ADR-002](docs/architecture/ADR-002-qwen-quantization.md) — Qwen com INT4
- [ADR-003](docs/architecture/ADR-003-react-agent.md) — Agente ReAct
- [ADR-004](docs/architecture/ADR-004-evaluation-strategy.md) — Estratégia de avaliação

## Referências

1. Yao, S. et al. (2023). _ReAct: Synergizing Reasoning and Acting in Language Models_. ICLR 2023.
2. Es, S. et al. (2024). _RAGAS: Automated Evaluation of Retrieval Augmented Generation_.
3. Mitchell, M. et al. (2019). _Model Cards for Model Reporting_. FAT* Conference.
4. OWASP (2025). _Top 10 for Large Language Model Applications_.
5. Brasil (2018). _Lei nº 13.709/2018 (LGPD)_.
6. FIAP (2025). _MLET Pós-Tech — Repositório mlet_.

## Licença

MIT
