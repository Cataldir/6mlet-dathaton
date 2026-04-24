"""pii_detection.py

Detecção de PII (Personally Identifiable Information) com Presidio.
Especializado para dados brasileiros (CPF, telefone BR).
"""
import logging

from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern

logger = logging.getLogger(__name__)


def create_br_analyzer() -> AnalyzerEngine:
    """Cria analisador com reconhecedores brasileiros customizados."""
    analyzer = AnalyzerEngine()

    cpf_pattern = Pattern(
        name="cpf_pattern",
        regex=r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b",
        score=0.9,
    )
    cpf_recognizer = PatternRecognizer(
        supported_entity="BR_CPF",
        patterns=[cpf_pattern],
        supported_language="pt",
    )
    analyzer.registry.add_recognizer(cpf_recognizer)

    phone_pattern = Pattern(
        name="br_phone_pattern",
        regex=r"\b\(?\d{2}\)?\s?\d{4,5}-?\d{4}\b",
        score=0.7,
    )
    phone_recognizer = PatternRecognizer(
        supported_entity="BR_PHONE",
        patterns=[phone_pattern],
        supported_language="pt",
    )
    analyzer.registry.add_recognizer(phone_recognizer)

    return analyzer


def scan_for_pii(text: str, language: str = "pt") -> list[dict]:
    """Escaneia texto para PII.

    Args:
        text: Texto a ser analisado.
        language: Idioma do texto.

    Returns:
        Lista de entidades PII encontradas.
    """
    analyzer = create_br_analyzer()

    results = analyzer.analyze(
        text=text,
        language=language,
        entities=[
            "PERSON",
            "EMAIL_ADDRESS",
            "PHONE_NUMBER",
            "BR_CPF",
            "BR_PHONE",
            "CREDIT_CARD",
        ],
    )

    findings = [
        {
            "entity_type": r.entity_type,
            "start": r.start,
            "end": r.end,
            "score": r.score,
            "text": text[r.start : r.end],
        }
        for r in results
    ]

    if findings:
        logger.warning("PII encontrado: %d entidades em %d chars", len(findings), len(text))

    return findings
