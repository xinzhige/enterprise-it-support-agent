from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class IntentLabel(str, Enum):
    IT_SUPPORT = "IT_support"
    HR_POLICY = "HR_policy"
    FINANCE = "Finance"


class IntentPrediction(BaseModel):
    intent: IntentLabel
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


class KnowledgeDocument(BaseModel):
    doc_id: str
    title: str
    category: IntentLabel
    keywords: list[str]
    content: str


class RetrievedDocument(BaseModel):
    doc: KnowledgeDocument
    score: float = Field(ge=0.0)
    matched_keywords: list[str] = Field(default_factory=list)


class ResetPasswordInput(BaseModel):
    user_id: str = Field(description="Employee or account identifier.")


class ResetPasswordOutput(BaseModel):
    user_id: str
    status: Literal["success", "failed"]
    temporary_password: str | None = None
    message: str


class CreateTicketInput(BaseModel):
    issue_type: str = Field(description="Short category for the issue.")
    description: str = Field(description="Concise issue summary for the help desk.")


class CreateTicketOutput(BaseModel):
    ticket_id: str
    issue_type: str
    status: Literal["open", "queued"]
    eta_hours: int
    message: str


class CheckSystemStatusInput(BaseModel):
    system_name: str = Field(description="System or service name to check.")


class CheckSystemStatusOutput(BaseModel):
    system_name: str
    status: Literal["operational", "degraded", "outage", "maintenance", "unknown"]
    details: str


class FinalResponse(BaseModel):
    answer: str
    intent: IntentLabel
    action_taken: str = Field(description="Summary of whether a tool was used.")
    follow_up: str | None = Field(default=None, description="Question or next step for the user.")
    cited_documents: list[str] = Field(default_factory=list)


class AgentDebugTrace(BaseModel):
    predicted_intent: IntentPrediction
    retrieved_documents: list[RetrievedDocument] = Field(default_factory=list)
    selected_tool: str | None = None
    tool_result: dict | None = None
    usage: dict[str, int] | None = None


class AgentExecutionResult(BaseModel):
    response: FinalResponse
    trace: AgentDebugTrace


class EvalExample(BaseModel):
    user_query: str
    expected_intent: IntentLabel
    expected_action: Literal["answer_only", "reset_password", "create_ticket", "check_system_status"]
