from __future__ import annotations
from typing import Dict, Any

from .state import AgentState
from .llm import callLlmText
from langchain_community.tools.tavily_search import TavilySearchResults

try:
    tavily = TavilySearchResults()
except Exception:
    tavily = None


def consumeIntent(agentState: AgentState):
    if agentState.detected_intents:
        agentState.detected_intents = agentState.detected_intents[1:]


def searchHandler(state: Dict[str, Any]) -> Dict[str, Any]:
    """Выполняет поиск в интернете"""
    if isinstance(state, AgentState):
        agent = state
    else:
        agent = AgentState(**state)
    query = agent.user_query

    try:
        if tavily:
            results = tavily.invoke({"query": query})
            text = "\n\n".join([r.get("content", "") for r in results])
        else:
            text = f"[Search stub] {query}"
    except Exception as e:
        text = f"[Search error] {e}"

    agent.intermediate_result = text
    consumeIntent(agent)
    return agent.model_dump()


def summarizeHandler(state: Dict[str, Any]) -> Dict[str, Any]:
    """Сокращает или обобщает текст"""
    if isinstance(state, AgentState):
        agent = state
    else:
        agent = AgentState(**state)
    text = agent.intermediate_result or agent.user_query

    prompt = "Кратко перескажи текст"
    try:
        summary = callLlmText(prompt, text)
    except Exception as e:
        summary = f"[Summarize error] {e}"

    agent.intermediate_result = summary
    consumeIntent(agent)
    return agent.model_dump()


def sentimentHandler(state: Dict[str, Any]) -> Dict[str, Any]:
    """Анализирует эмоциональную окраску текста"""
    if isinstance(state, AgentState):
        agent = state
    else:
        agent = AgentState(**state)
    text = agent.intermediate_result or agent.user_query

    prompt = "Определи тональность текста и коротко объясни"
    try:
        sentiment = callLlmText(prompt, text)
    except Exception as e:
        sentiment = f"[Sentiment error] {e}"

    agent.intermediate_result = sentiment
    consumeIntent(agent)
    return agent.model_dump()


def fallbackHandler(state: Dict[str, Any]) -> Dict[str, Any]:
    """Обрабатывает запросы без явных интентов"""
    if isinstance(state, AgentState):
        agent = state
    else:
        agent = AgentState(**state)

    prompt = "Ответь на запрос"
    try:
        answer = callLlmText(prompt, agent.user_query)
    except Exception as e:
        answer = f"[Fallback error] {e}"

    agent.intermediate_result = answer
    consumeIntent(agent)
    return agent.model_dump()


def finalizeHandler(state: Dict[str, Any]) -> Dict[str, Any]:
    """Формирует итоговый ответ"""
    if isinstance(state, AgentState):
        agent = state
    else:
        agent = AgentState(**state)

    agent.final_answer = agent.intermediate_result or agent.user_query
    return agent.model_dump()
