import pytest
from unittest.mock import patch
from agent.intents import orderIntents, detectIntents, INTENT_PRIORITY


class TestOrderIntents:
    def test_order_intents(self):
        assert orderIntents(["summarize", "search"]) == ["search", "summarize"]
        assert orderIntents(["sentiment", "search", "summarize", "none"]) == INTENT_PRIORITY
        assert orderIntents(["search", "search", "summarize"]) == ["search", "summarize"]
        assert orderIntents(["search", "invalid", "summarize"]) == ["search", "summarize"]
        assert orderIntents(["SEARCH", "Summarize"]) == ["search", "summarize"]
        assert orderIntents([" search ", "summarize"]) == ["search", "summarize"]
        assert orderIntents([]) == []


class TestDetectIntents:
    @patch("agent.intents.callLlmJson")
    def test_detect_intents(self, mockLlm):
        mockLlm.return_value = {"intents": ["search", "summarize"]}
        result = detectIntents("Найди и перескажи")
        assert result == ["search", "summarize"]
        mockLlm.return_value = {"intents": ["summarize", "search"]}
        result = detectIntents("Запрос")
        assert result == ["search", "summarize"]

    @patch("agent.intents.callLlmJson")
    def test_detect_intents_fallback(self, mockLlm):
        testCases = [
            ({"intents": []}, ["none"]),
            ({}, ["none"]),
            (Exception("API error"), ["none"]),
        ]
        for mockValue, expected in testCases:
            if isinstance(mockValue, Exception):
                mockLlm.side_effect = mockValue
            else:
                mockLlm.side_effect = None
                mockLlm.return_value = mockValue
            result = detectIntents("Запрос")
            assert result == expected

    @patch("agent.intents.callLlmJson")
    def test_detect_intents_with_invalid_intents(self, mockLlm):
        mockLlm.return_value = {"intents": ["search", "invalid", "summarize"]}
        result = detectIntents("Запрос")
        assert result == ["search", "summarize"]
        assert "invalid" not in result
