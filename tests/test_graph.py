import pytest
from unittest.mock import patch, Mock
from agent.graph import buildGraph, buildDynamicGraph, intentRecognitionNode
from agent.state import AgentState


class TestIntentRecognitionNode:
    @patch("agent.graph.detectIntents")
    def test_intentRecognitionNode(self, mock_detect):
        mock_detect.return_value = ["search", "summarize"]
        state = {
            "user_query": "Найди и перескажи",
            "detected_intents": [],
            "intermediate_result": "",
            "final_answer": "",
        }
        result = intentRecognitionNode(state)
        assert result["detected_intents"] == ["search", "summarize"]
        assert result["user_query"] == "Найди и перескажи"
        mock_detect.assert_called_once_with("Найди и перескажи")


class TestGraphIntegration:
    @patch("agent.intents.callLlmJson")
    @patch("agent.handlers.callLlmText")
    @patch("agent.handlers.tavily", None)
    def test_graph_execution_legacy_mode(self, mock_llm_text, mock_llm_json):
        mock_llm_json.return_value = {"intents": ["search", "summarize"]}
        mock_llm_text.return_value = "Результат"
        graph = buildGraph()
        state = AgentState(user_query="Найди и перескажи").model_dump()
        result = graph.invoke(state)
        assert result["final_answer"] != ""

    @patch("agent.intents.callLlmJson")
    def test_graph_intent_detection_error(self, mock_llm_json):
        mock_llm_json.side_effect = Exception("API error")
        graph = buildGraph()
        state = AgentState(user_query="Запрос").model_dump()
        result = graph.invoke(state)
        assert result["final_answer"] != ""

    @patch("agent.intents.callLlmJson")
    @patch("agent.handlers.callLlmText")
    @patch("agent.handlers.tavily", None)
    def test_dynamic_graph_execution(self, mock_llm_text, mock_llm_json):
        mock_llm_json.return_value = {"intents": ["search", "summarize"]}
        mock_llm_text.return_value = "Результат"
        
        graph = buildGraph(["search", "summarize"])
        state = AgentState(user_query="Найди и перескажи", detected_intents=["search", "summarize"]).model_dump()
        result = graph.invoke(state)
        assert result["final_answer"] != ""

    @patch("agent.intents.callLlmJson")
    @patch("agent.handlers.callLlmText")
    @patch("agent.handlers.tavily", None)
    def test_buildDynamicGraph(self, mock_llm_text, mock_llm_json):
        mock_llm_json.return_value = {"intents": ["search", "summarize"]}
        mock_llm_text.return_value = "Результат"
        
        graph, intents = buildDynamicGraph("Найди и перескажи")
        state = AgentState(user_query="Найди и перескажи", detected_intents=intents).model_dump()
        result = graph.invoke(state)
        assert result["final_answer"] != ""
        assert len(result["detected_intents"]) == 0

    @patch("agent.intents.callLlmJson")
    @patch("agent.handlers.callLlmText")
    @patch("agent.handlers.tavily", None)
    def test_dynamic_graph_with_single_intent(self, mock_llm_text, mock_llm_json):
        mock_llm_json.return_value = {"intents": ["search"]}
        mock_llm_text.return_value = "Результат"
        
        graph = buildGraph(["search"])
        state = AgentState(user_query="Найди информацию", detected_intents=["search"]).model_dump()
        result = graph.invoke(state)
        
        assert result["final_answer"] != ""
        assert len(result["detected_intents"]) == 0

    @patch("agent.intents.callLlmJson")
    @patch("agent.handlers.callLlmText")
    @patch("agent.handlers.tavily", None)
    def test_dynamic_graph_with_multiple_intents(self, mock_llm_text, mock_llm_json):
        mock_llm_json.return_value = {"intents": ["search", "summarize", "sentiment"]}
        mock_llm_text.return_value = "Результат"
        
        graph = buildGraph(["search", "summarize", "sentiment"])
        state = AgentState(user_query="Найди, перескажи и определи тональность", detected_intents=["search", "summarize", "sentiment"]).model_dump()
        result = graph.invoke(state)
        
        assert result["final_answer"] != ""

    @patch("agent.intents.callLlmJson")
    @patch("agent.handlers.callLlmText")
    def test_dynamic_graph_with_none_intent(self, mock_llm_text, mock_llm_json):
        mock_llm_json.return_value = {"intents": ["none"]}
        mock_llm_text.return_value = "Ответ"
        
        graph = buildGraph(["none"])
        state = AgentState(user_query="Обычный вопрос", detected_intents=["none"]).model_dump()
        result = graph.invoke(state)
        
        assert result["final_answer"] != ""
