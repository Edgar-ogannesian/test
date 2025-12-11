from __future__ import annotations
from langgraph.graph import StateGraph, END

from typing import Dict, List

from .state import AgentState, IntentLiteral
from .intents import detectIntents
from .handlers import (
    searchHandler,
    summarizeHandler,
    sentimentHandler,
    fallbackHandler,
    finalizeHandler,
)

INTENT_TO_NODE: Dict[IntentLiteral, tuple[str, callable]] = {
    "search": ("search_tool_handler", searchHandler),
    "summarize": ("summarize_handler", summarizeHandler),
    "sentiment": ("sentiment_handler", sentimentHandler),
    "none": ("fallback_handler", fallbackHandler),
}


def intentRecognitionNode(state: Dict) -> Dict:
    """Определяет интенты из запроса"""
    if isinstance(state, AgentState):
        agent = state
    else:
        agent = AgentState(**state)
    if not agent.detected_intents:
        agent.detected_intents = detectIntents(agent.user_query)
    return agent.model_dump()


def buildGraph(intents: List[IntentLiteral] | None = None) -> StateGraph:
    """Строит граф на основе интентов"""
    graph = StateGraph(AgentState)

    graph.add_node("intent_recognition_node", intentRecognitionNode)
    graph.add_node("finalize_node", finalizeHandler)

    if intents is None:
        from .router import routing
        
        graph.add_node("search_tool_handler", searchHandler)
        graph.add_node("summarize_handler", summarizeHandler)
        graph.add_node("sentiment_handler", sentimentHandler)
        graph.add_node("fallback_handler", fallbackHandler)

        graph.set_entry_point("intent_recognition_node")

        for name in [
            "intent_recognition_node",
            "search_tool_handler",
            "summarize_handler",
            "sentiment_handler",
            "fallback_handler",
        ]:
            graph.add_conditional_edges(
                name,
                routing,
                {
                    "search_tool_handler": "search_tool_handler",
                    "summarize_handler": "summarize_handler",
                    "sentiment_handler": "sentiment_handler",
                    "fallback_handler": "fallback_handler",
                    "finalize_node": "finalize_node",
                },
            )
    else:
        graph.set_entry_point("intent_recognition_node")
        
        node_sequence = ["intent_recognition_node"]
        added_nodes = {"intent_recognition_node", "finalize_node"}
        
        for intent in intents:
            node_name, handler = INTENT_TO_NODE[intent]
            if node_name not in added_nodes:
                graph.add_node(node_name, handler)
                added_nodes.add(node_name)
            node_sequence.append(node_name)
        
        node_sequence.append("finalize_node")
        
        for i in range(len(node_sequence) - 1):
            current_node = node_sequence[i]
            next_node = node_sequence[i + 1]
            graph.add_edge(current_node, next_node)
        
        graph.add_edge("finalize_node", END)

    return graph.compile()


def buildDynamicGraph(query: str):
    """Определяет интенты и строит граф динамически"""
    intents = detectIntents(query)
    return buildGraph(intents), intents
