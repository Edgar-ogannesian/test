import pytest
from unittest.mock import Mock, patch
from agent.state import AgentState


@pytest.fixture
def sample_state():
    return AgentState(
        user_query="Тестовый запрос",
        detected_intents=[],
        intermediate_result="",
        final_answer="",
    )


@pytest.fixture
def mock_llm_json():
    with patch("agent.intents.callLlmJson") as mock:
        yield mock


@pytest.fixture
def mock_llm_text():
    with patch("agent.handlers.callLlmText") as mock:
        yield mock


@pytest.fixture
def mock_tavily():
    with patch("agent.handlers.tavily") as mock:
        mock.invoke.return_value = [
            {"content": "Результат поиска 1"},
            {"content": "Результат поиска 2"},
        ]
        yield mock
