from __future__ import annotations
from typing import List, Literal
from pydantic import BaseModel, Field

IntentLiteral = Literal["search", "summarize", "sentiment", "none"]


class AgentState(BaseModel):
    user_query: str
    detected_intents: List[IntentLiteral] = Field(default_factory=list)
    intermediate_result: str = ""
    final_answer: str = ""
