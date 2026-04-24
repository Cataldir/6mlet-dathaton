# OWASP Top 10 for LLM Applications — Mapeamento

> Referência: [OWASP Top 10 for LLM Applications (2025)](https://owasp.org/www-project-top-10-for-large-language-model-applications/)

## Ameaças Mapeadas (≥ 5)

### LLM01: Prompt Injection

**Descrição**: Atacante manipula input para alterar comportamento do LLM.

**Mitigação implementada**:
- `InputGuardrail` com regex patterns para 8+ padrões conhecidos
- Limite de tamanho de input (4096 chars)
- Sanitização antes de envio ao modelo

**Evidência**: `tests/test_guardrails.py::test_known_injections`

---

### LLM02: Insecure Output Handling

**Descrição**: Output do LLM pode conter código malicioso, PII ou instruções perigosas.

**Mitigação implementada**:
- `OutputGuardrail` com Presidio para detecção e anonimização de PII
- Respostas como texto puro (sem execução de código)
- Validação de schema Pydantic no response

**Evidência**: `src/security/guardrails.py::OutputGuardrail.sanitize`

---

### LLM03: Training Data Poisoning

**Descrição**: Dados de treinamento comprometidos afetam comportamento do modelo.

**Mitigação implementada**:
- Dados de mercado vêm de fonte confiável (Yahoo Finance)
- Schema validation com Pandera para features
- DVC para versionamento e rastreabilidade de dados
- Drift detection (Evidently) detecta anomalias nos dados

**Evidência**: `src/monitoring/drift.py`, `tests/test_features.py`

---

### LLM04: Model Denial of Service

**Descrição**: Inputs maliciosos que causam consumo excessivo de recursos.

**Mitigação implementada**:
- `max_new_tokens=512` limita geração do LLM
- `max_iterations=10` no agente ReAct previne loops infinitos
- `max_length=4096` no InputGuardrail
- ProcessPoolExecutor com 1 worker para treinamento

**Evidência**: `src/agent/react_agent.py`, `src/serving/app.py`

---

### LLM06: Sensitive Information Disclosure

**Descrição**: LLM pode vazar informações sensíveis no output.

**Mitigação implementada**:
- Presidio PII detection no output (CPF, email, telefone, cartão)
- Reconhecedores customizados para dados brasileiros (BR_CPF, BR_PHONE)
- Nenhum dado pessoal nos dados de treinamento

**Evidência**: `src/security/pii_detection.py`

---

### LLM07: Insecure Plugin Design

**Descrição**: Tools/plugins do agente podem ser explorados.

**Mitigação implementada**:
- Tools são read-only (stock_lookup, technical_analysis)
- Nenhuma tool tem acesso de escrita ao filesystem
- Input das tools é sanitizado pelo InputGuardrail antes
- Tools usam apenas APIs públicas (Yahoo Finance)

**Evidência**: `src/agent/tools.py`

---

### LLM09: Overreliance

**Descrição**: Usuários confiam demais nas respostas do LLM.

**Mitigação implementada**:
- Model Card documenta limitações explicitamente
- System Card inclui aviso de uso auxiliar
- Respostas incluem disclaimer sobre natureza probabilística
- Métrica de negócio (σ tolerance) quantifica incerteza

**Evidência**: `docs/MODEL_CARD.md`, `docs/SYSTEM_CARD.md`

## Resumo

| Ameaça OWASP | Severidade | Mitigação | Status |
|---|---|---|---|
| LLM01: Prompt Injection | Alta | InputGuardrail (8 patterns) | ✅ Implementado |
| LLM02: Insecure Output | Média | OutputGuardrail + Presidio | ✅ Implementado |
| LLM03: Data Poisoning | Média | Schema validation + DVC + Drift | ✅ Implementado |
| LLM04: Model DoS | Média | Token/iteration limits | ✅ Implementado |
| LLM06: Info Disclosure | Alta | PII detection (BR) | ✅ Implementado |
| LLM07: Insecure Plugins | Baixa | Read-only tools | ✅ Implementado |
| LLM09: Overreliance | Média | Documentation + disclaimers | ✅ Documentado |
