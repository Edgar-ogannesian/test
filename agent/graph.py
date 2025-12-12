from __future__ import annotations
from typing import Dict, List
from langgraph.graph import StateGraph, END
from .handlers import (
    searchHandler,
    summarizeHandler,
    sentimentHandler,
    fallbackHandler,
    finalizeHandler,
)
from .intents import detectIntents
from .state import AgentState, IntentLiteral

INTENT_TO_NODE: Dict[IntentLiteral, tuple[str, callable]] = {
    "search": ("search_tool_handler", searchHandler),
    "summarize": ("summarize_handler", summarizeHandler),
    "sentiment": ("sentiment_handler", sentimentHandler),
    "none": ("fallback_handler", fallbackHandler),
}

def intentRecognitionNode(state: Dict) -> Dict:
    if isinstance(state, AgentState):
        agent = state
    else:
        agent = AgentState(**state)
    if not agent.detectedIntents:
        agent.detectedIntents = detectIntents(agent.userQuery)
    return agent.model_dump()

def buildGraph(intents: List[IntentLiteral] | None = None) -> StateGraph:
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

        nodeSequence = ["intent_recognition_node"]
        addedNodes = {"intent_recognition_node", "finalize_node"}

        for intent in intents:
            nodeName, handler = INTENT_TO_NODE[intent]
            if nodeName not in addedNodes:
                graph.add_node(nodeName, handler)
                addedNodes.add(nodeName)
            nodeSequence.append(nodeName)

        nodeSequence.append("finalize_node")

        for i in range(len(nodeSequence) - 1):
            currentNode = nodeSequence[i]
            nextNode = nodeSequence[i + 1]
            graph.add_edge(currentNode, nextNode)

        graph.add_edge("finalize_node", END)

    return graph.compile()

def buildDynamicGraph(query: str):
    intents = detectIntents(query)
    return buildGraph(intents), intents
















