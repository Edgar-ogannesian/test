from __future__ import annotations
from typing import Dict, Any

from .state import AgentState
from pydantic import ValidationError


def routing(state: Dict[str, Any]) -> str:
    """Маршрутизирует запрос к нужному обработчику"""
    try:
        if isinstance(state, AgentState):
            agent = state
        else:
            agent = AgentState(**state)
    except ValidationError:
        return "fallback_handler"

    if not agent.detected_intents:
        return "finalize_node"

    intent = agent.detected_intents[0]

    match intent:
        case "search":
            return "search_tool_handler"
        case "summarize":
            return "summarize_handler"
        case "sentiment":
            return "sentiment_handler"
        case "none":
            return "fallback_handler"

    return "fallback_handler"
