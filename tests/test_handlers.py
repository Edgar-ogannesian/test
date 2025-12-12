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
            userQuery="Тест",
            detectedIntents=["search", "summarize"],
        )
        consumeIntent(state)
        assert state.detectedIntents == ["summarize"]

class TestSearchHandler:
    @patch("agent.handlers.tavily")
    def test_searchHandler_with_tavily(self, mock_tavily):
        mock_tavily.invoke.return_value = [
            {"content": "Результат 1"},
            {"content": "Результат 2"},
        ]
        state = {
            "userQuery": "Найди информацию",
            "detectedIntents": ["search"],
            "intermediateResult": "",
            "finalAnswer": "",
        }
        result = searchHandler(state)
        assert "Результат 1" in result["intermediateResult"]
        assert "Результат 2" in result["intermediateResult"]
        assert result["detectedIntents"] == []
        mock_tavily.invoke.assert_called_once_with({"query": "Найди информацию"})

    @patch("agent.handlers.tavily", None)
    def test_searchHandler_without_tavily(self):
        state = {
            "userQuery": "Найди информацию",
            "detectedIntents": ["search"],
            "intermediateResult": "",
            "finalAnswer": "",
        }
        result = searchHandler(state)
        assert "[Search stub]" in result["intermediateResult"]
        assert "Найди информацию" in result["intermediateResult"]
        assert result["detectedIntents"] == []

    @patch("agent.handlers.tavily")
    def test_searchHandler_tavily_error(self, mock_tavily):
        mock_tavily.invoke.side_effect = Exception("API error")
        state = {
            "userQuery": "Найди информацию",
            "detectedIntents": ["search"],
            "intermediateResult": "",
            "finalAnswer": "",
        }
        result = searchHandler(state)
        assert "[Search error]" in result["intermediateResult"]
        assert result["detectedIntents"] == []

class TestSummarizeHandler:
    @patch("agent.handlers.callLlmText")
    def test_summarizeHandler(self, mock_llm):
        mock_llm.return_value = "Краткое содержание"
        state = {
            "userQuery": "Запрос",
            "detectedIntents": ["summarize"],
            "intermediateResult": "Длинный текст",
            "finalAnswer": "",
        }
        result = summarizeHandler(state)
        assert result["intermediateResult"] == "Краткое содержание"
        assert result["detectedIntents"] == []

class TestSentimentHandler:
    @patch("agent.handlers.callLlmText")
    def test_sentimentHandler(self, mock_llm):
        mock_llm.return_value = "Позитивная тональность"
        state = {
            "userQuery": "Запрос",
            "detectedIntents": ["sentiment"],
            "intermediateResult": "Отличный продукт",
            "finalAnswer": "",
        }
        result = sentimentHandler(state)
        assert result["intermediateResult"] == "Позитивная тональность"
        assert result["detectedIntents"] == []

class TestFallbackHandler:
    @patch("agent.handlers.callLlmText")
    def test_fallbackHandler(self, mock_llm):
        mock_llm.return_value = "Ответ на вопрос"
        state = {
            "userQuery": "Обычный вопрос",
            "detectedIntents": ["none"],
            "intermediateResult": "",
            "finalAnswer": "",
        }
        result = fallbackHandler(state)
        assert result["intermediateResult"] == "Ответ на вопрос"
        assert result["detectedIntents"] == []

class TestFinalizeHandler:
    def test_finalizeHandler(self):
        state = {
            "userQuery": "Запрос",
            "detectedIntents": [],
            "intermediateResult": "Промежуточный результат",
            "finalAnswer": "",
        }
        result = finalizeHandler(state)
        assert result["finalAnswer"] == "Промежуточный результат"














        