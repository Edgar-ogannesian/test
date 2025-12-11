from __future__ import annotations
from typing import List
from .state import IntentLiteral
from .llm import callLlmJson

INTENT_PRIORITY: List[IntentLiteral] = ["search", "summarize", "sentiment", "none"]


def orderIntents(intents: List[str]) -> List[IntentLiteral]:
    normalized = [
        intent.lower().strip()
        for intent in intents
        if intent.lower().strip() in INTENT_PRIORITY
    ]

    ordered: List[IntentLiteral] = []
    for intent in INTENT_PRIORITY:
        if intent in normalized:
            ordered.append(intent)
    return ordered


def detectIntents(query: str) -> List[IntentLiteral]:
    """Определяет интенты из запроса пользователя"""
    systemPrompt = (
        "Ты — классификатор интентов возвращай json формата "
        "{\"intents\": [\"search\" ...]}"
    )
    userPrompt = f"Запрос\n{query}"

    try:
        raw = callLlmJson(systemPrompt, userPrompt)
        intents = raw.get("intents", [])
        intents = orderIntents(intents)
        return intents or ["none"]
    except Exception:
        return ["none"]
