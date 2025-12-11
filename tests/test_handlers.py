import pytest
from unittest.mock import Mock, patch
from agent.handlers import (
    searchHandler,
    summarizeHandler,
    sentimentHandler,
    fallbackHandler,
    finalizeHandler,
    consumeIntent,
)
from agent.state import AgentState


class TestConsumeIntent:
    def test_consumeIntent(self):
        state = AgentState(
            user_query="Тест",
            detected_intents=["search", "summarize"],
        )
        consumeIntent(state)
        assert state.detected_intents == ["summarize"]


class TestSearchHandler:
    @patch("agent.handlers.tavily")
    def test_searchHandler_with_tavily(self, mock_tavily):
        mock_tavily.invoke.return_value = [
            {"content": "Результат 1"},
            {"content": "Результат 2"},
        ]
        state = {
            "user_query": "Найди информацию",
            "detected_intents": ["search"],
            "intermediate_result": "",
            "final_answer": "",
        }
        result = searchHandler(state)
        assert "Результат 1" in result["intermediate_result"]
        assert "Результат 2" in result["intermediate_result"]
        assert result["detected_intents"] == []
        mock_tavily.invoke.assert_called_once_with({"query": "Найди информацию"})

    @patch("agent.handlers.tavily", None)
    def test_searchHandler_without_tavily(self):
        state = {
            "user_query": "Найди информацию",
            "detected_intents": ["search"],
            "intermediate_result": "",
            "final_answer": "",
        }
        result = searchHandler(state)
        assert "[Search stub]" in result["intermediate_result"]
        assert "Найди информацию" in result["intermediate_result"]
        assert result["detected_intents"] == []

    @patch("agent.handlers.tavily")
    def test_searchHandler_tavily_error(self, mock_tavily):
        mock_tavily.invoke.side_effect = Exception("API error")
        state = {
            "user_query": "Найди информацию",
            "detected_intents": ["search"],
            "intermediate_result": "",
            "final_answer": "",
        }
        result = searchHandler(state)
        assert "[Search error]" in result["intermediate_result"]
        assert result["detected_intents"] == []


class TestSummarizeHandler:
    @patch("agent.handlers.callLlmText")
    def test_summarizeHandler(self, mock_llm):
        mock_llm.return_value = "Краткое содержание"
        state = {
            "user_query": "Запрос",
            "detected_intents": ["summarize"],
            "intermediate_result": "Длинный текст",
            "final_answer": "",
        }
        result = summarizeHandler(state)
        assert result["intermediate_result"] == "Краткое содержание"
        assert result["detected_intents"] == []


class TestSentimentHandler:
    @patch("agent.handlers.callLlmText")
    def test_sentimentHandler(self, mock_llm):
        mock_llm.return_value = "Позитивная тональность"
        state = {
            "user_query": "Запрос",
            "detected_intents": ["sentiment"],
            "intermediate_result": "Отличный продукт",
            "final_answer": "",
        }
        result = sentimentHandler(state)
        assert result["intermediate_result"] == "Позитивная тональность"
        assert result["detected_intents"] == []


class TestFallbackHandler:
    @patch("agent.handlers.callLlmText")
    def test_fallbackHandler(self, mock_llm):
        mock_llm.return_value = "Ответ на вопрос"
        state = {
            "user_query": "Обычный вопрос",
            "detected_intents": ["none"],
            "intermediate_result": "",
            "final_answer": "",
        }
        result = fallbackHandler(state)
        assert result["intermediate_result"] == "Ответ на вопрос"
        assert result["detected_intents"] == []


class TestFinalizeHandler:
    def test_finalizeHandler(self):
        state = {
            "user_query": "Запрос",
            "detected_intents": [],
            "intermediate_result": "Промежуточный результат",
            "final_answer": "",
        }
        result = finalizeHandler(state)
        assert result["final_answer"] == "Промежуточный результат"
