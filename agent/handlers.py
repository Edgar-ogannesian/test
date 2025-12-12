from __future__ import annotations
from typing import Dict, Any, Optional
from langchain_community.tools.tavily_search import TavilySearchResults
from .config import config
from .llm import callLlmText
from .state import AgentState

tavily: Optional[TavilySearchResults] = None

if config.TAVILY_API_KEY:
    try:
        tavily = TavilySearchResults(api_key=config.TAVILY_API_KEY)
    except Exception:
        tavily = None

def consumeIntent(agentState: AgentState):
    if agentState.detectedIntents:
        agentState.detectedIntents = agentState.detectedIntents[1:]

def searchHandler(state: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(state, AgentState):
        agent = state
    else:
        agent = AgentState(**state)
    query = agent.userQuery

    try:
        if tavily:
            results = tavily.invoke({"query": query})
            text = "\n\n".join([r.get("content", "") for r in results])
        else:
            text = f"[Search stub] {query}"
    except Exception as e:
        text = f"[Search error] {e}"

    agent.intermediateResult = text
    consumeIntent(agent)
    return agent.model_dump()


def summarizeHandler(state: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(state, AgentState):
        agent = state
    else:
        agent = AgentState(**state)
    text = agent.intermediateResult or agent.userQuery

    prompt = "Кратко перескажи текст"
    try:
        summary = callLlmText(prompt, text)
    except Exception as e:
        summary = f"[Summarize error] {e}"

    agent.intermediateResult = summary
    consumeIntent(agent)
    return agent.model_dump()

def sentimentHandler(state: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(state, AgentState):
        agent = state
    else:
        agent = AgentState(**state)
    text = agent.intermediateResult or agent.userQuery

    prompt = "Определи тональность текста и коротко объясни"
    try:
        sentiment = callLlmText(prompt, text)
    except Exception as e:
        sentiment = f"[Sentiment error] {e}"

    agent.intermediateResult = sentiment
    consumeIntent(agent)
    return agent.model_dump()

def fallbackHandler(state: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(state, AgentState):
        agent = state
    else:
        agent = AgentState(**state)

    prompt = "Ответь на запрос"
    try:
        answer = callLlmText(prompt, agent.userQuery)
    except Exception as e:
        answer = f"[Fallback error] {e}"

    agent.intermediateResult = answer
    consumeIntent(agent)
    return agent.model_dump()

def finalizeHandler(state: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(state, AgentState):
        agent = state
    else:
        agent = AgentState(**state)

    agent.finalAnswer = agent.intermediateResult or agent.userQuery
    return agent.model_dump()











