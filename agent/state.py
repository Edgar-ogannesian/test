from __future__ import annotations
from typing import List, Literal
from pydantic import BaseModel, Field

IntentLiteral = Literal["search", "summarize", "sentiment", "none"]

class AgentState(BaseModel):
    userQuery: str
    detectedIntents: List[IntentLiteral] = Field(default_factory=list)
    intermediateResult: str = ""
    finalAnswer: str = ""









    