"""llm_judge.py

Avaliação LLM-as-judge com ≥ 3 critérios.
Inclui critério de negócio (adequação financeira).
"""
import json
import logging
from pathlib import Path

from src.serving.llm_serving import generate_response

logger = logging.getLogger(__name__)

JUDGE_PROMPT_TEMPLATE = """Você é um avaliador especializado em análise financeira.
Avalie a resposta abaixo em 3 critérios, dando nota de 1 a 5 para cada:

1. **Precisão técnica**: A resposta contém informações financeiras corretas?
2. **Relevância**: A resposta aborda diretamente a pergunta?
3. **Adequação ao negócio**: A resposta é útil para decisões de investimento?

Pergunta: {question}
Resposta: {answer}
Contexto esperado: {ground_truth}

Responda APENAS em JSON com o formato:
{{"precisao_tecnica": <1-5>, "relevancia": <1-5>, "adequacao_negocio": <1-5>, "justificativa": "<texto>"}}
"""


def evaluate_with_judge(
    golden_set_path: str | Path,
    answers: list[str],
) -> list[dict]:
    """Avalia respostas usando LLM-as-judge.

    Args:
        golden_set_path: Caminho para golden set JSON.
        answers: Lista de respostas geradas pelo agente.

    Returns:
        Lista de avaliações com scores e justificativas.
    """
    with open(golden_set_path) as f:
        golden_set = json.load(f)

    evaluations = []
    for item, answer in zip(golden_set, answers):
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            question=item["query"],
            answer=answer,
            ground_truth=item["expected_answer"],
        )

        raw = generate_response(prompt, temperature=0.0)

        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            result = {
                "precisao_tecnica": 0,
                "relevancia": 0,
                "adequacao_negocio": 0,
                "justificativa": f"Erro ao parsear resposta do judge: {raw[:200]}",
            }

        evaluations.append(result)

    # Resumo
    avg_scores = {
        "precisao_tecnica_avg": sum(e.get("precisao_tecnica", 0) for e in evaluations) / max(len(evaluations), 1),
        "relevancia_avg": sum(e.get("relevancia", 0) for e in evaluations) / max(len(evaluations), 1),
        "adequacao_negocio_avg": sum(e.get("adequacao_negocio", 0) for e in evaluations) / max(len(evaluations), 1),
    }

    logger.info("LLM-as-judge scores: %s", avg_scores)
    return evaluations


def evaluate_prompt_variants(
    question: str,
    prompt_variants: list[str],
) -> list[dict[str, float]]:
    """A/B test de variantes de prompt.

    Args:
        question: Pergunta de teste.
        prompt_variants: Lista de system prompts diferentes.

    Returns:
        Lista de scores por variante.
    """
    results = []
    for variant in prompt_variants:
        answer = generate_response(f"{variant}\n\nPergunta: {question}")
        judge_prompt = JUDGE_PROMPT_TEMPLATE.format(
            question=question,
            answer=answer,
            ground_truth="N/A",
        )
        raw = generate_response(judge_prompt, temperature=0.0)
        try:
            scores = json.loads(raw)
        except json.JSONDecodeError:
            scores = {"precisao_tecnica": 0, "relevancia": 0, "adequacao_negocio": 0}
        results.append(scores)

    return results
