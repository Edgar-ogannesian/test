import pytest
from agent.router import routing
from agent.state import AgentState


class TestRouting:
    def test_routing_intents(self):
        testCases = [
            (["search"], "search_tool_handler"),
            (["summarize"], "summarize_handler"),
            (["sentiment"], "sentiment_handler"),
            (["none"], "fallback_handler"),
            ([], "finalize_node"),
            (["search", "summarize"], "search_tool_handler"),
        ]
        for intents, expected in testCases:
            state = {
                "userQuery": "Запрос",
                "detectedIntents": intents,
                "intermediateResult": "",
                "finalAnswer": "",
            }
            assert routing(state) == expected

    def test_routing_unknown_intent(self):
        state = {
            "userQuery": "Запрос",
            "detectedIntents": ["unknown"],
            "intermediateResult": "",
            "finalAnswer": "",
        }
        assert routing(state) == "fallback_handler"



