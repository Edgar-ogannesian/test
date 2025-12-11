import pytest
from agent.state import AgentState, IntentLiteral


class TestAgentState:
    def test_detected_intents_default_factory(self):
        state1 = AgentState(user_query="Тест 1")
        state2 = AgentState(user_query="Тест 2")
        assert state1.detected_intents == []
        assert state2.detected_intents == []
        state1.detected_intents.append("search")
        assert state2.detected_intents == []

    def test_model_dump(self):
        state = AgentState(
            user_query="Запрос",
            detected_intents=["search"],
            intermediate_result="Результат",
        )
        dumped = state.model_dump()
        assert isinstance(dumped, dict)
        assert dumped["user_query"] == "Запрос"
        assert dumped["detected_intents"] == ["search"]
        assert dumped["intermediate_result"] == "Результат"
        assert dumped["final_answer"] == ""
