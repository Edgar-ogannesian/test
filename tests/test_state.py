import pytest
from agent.state import AgentState, IntentLiteral


class TestAgentState:
    def test_detected_intents_default_factory(self):
        state1 = AgentState(userQuery="Тест 1")
        state2 = AgentState(userQuery="Тест 2")
        assert state1.detectedIntents == []
        assert state2.detectedIntents == []
        state1.detectedIntents.append("search")
        assert state2.detectedIntents == []

    def test_model_dump(self):
        state = AgentState(
            userQuery="Запрос",
            detectedIntents=["search"],
            intermediateResult="Результат",
        )
        dumped = state.model_dump()
        assert isinstance(dumped, dict)
        assert dumped["userQuery"] == "Запрос"
        assert dumped["detectedIntents"] == ["search"]
        assert dumped["intermediateResult"] == "Результат"
        assert dumped["finalAnswer"] == ""








