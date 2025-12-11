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
                "user_query": "Запрос",
                "detected_intents": intents,
                "intermediate_result": "",
                "final_answer": "",
            }
            assert routing(state) == expected

    def test_routing_unknown_intent(self):
        state = {
            "user_query": "Запрос",
            "detected_intents": ["unknown"],
            "intermediate_result": "",
            "final_answer": "",
        }
        assert routing(state) == "fallback_handler"


