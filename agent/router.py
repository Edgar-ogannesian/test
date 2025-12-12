from __future__ import annotations
from typing import Dict, Any
from pydantic import ValidationError
from .state import AgentState


def routing(state: Dict[str, Any]) -> str:
    try:
        if isinstance(state, AgentState):
            agent = state
        else:
            agent = AgentState(**state)
    except ValidationError:
        return "fallback_handler"

    if not agent.detectedIntents:
        return "finalize_node"

    intent = agent.detectedIntents[0]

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





















