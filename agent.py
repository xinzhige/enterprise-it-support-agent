from __future__ import annotations

import logging
import os
from typing import Any

from dotenv import load_dotenv
from pydantic_ai import Agent

from knowledge_base import retrieve_documents
from models import AgentDebugTrace, AgentExecutionResult, FinalResponse, IntentLabel, IntentPrediction
from tools import AgentDependencies, check_system_status, create_ticket, reset_password


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "openai:gpt-5.4-mini")


classifier_agent = Agent(
    OPENAI_MODEL,
    output_type=IntentPrediction,
    instructions=(
        "You classify enterprise help requests. Choose exactly one intent from IT_support, HR_policy, or Finance. "
        "Prefer IT_support for access, devices, VPN, passwords, email, MFA, software, and outages. "
        "Prefer HR_policy for PTO, benefits, leave, attendance, and remote work rules. "
        "Prefer Finance for payroll, expenses, reimbursements, invoices, budgets, and payments."
    ),
)


support_agent = Agent(
    OPENAI_MODEL,
    deps_type=AgentDependencies,
    output_type=FinalResponse,
    tools=[reset_password, create_ticket, check_system_status],
    instructions=(
        "You are an enterprise IT support assistant similar to an internal employee help desk agent. "
        "Use the predicted intent and retrieved knowledge snippets in the prompt. "
        "Call tools only when they are genuinely helpful and the user supplied enough detail. "
        "Never invent a user_id for password resets. If a tool is not needed, answer directly from the knowledge base context. "
        "In the final response, explain what you did, reference the relevant document titles, and be concise and practical."
    ),
)


def _heuristic_classify(query: str) -> IntentPrediction:
    text = query.lower()
    if any(word in text for word in ["vpn", "password", "login", "email", "mfa", "laptop", "account", "system"]):
        intent = IntentLabel.IT_SUPPORT
    elif any(word in text for word in ["pto", "vacation", "benefits", "leave", "remote", "hybrid"]):
        intent = IntentLabel.HR_POLICY
    else:
        intent = IntentLabel.FINANCE
    return IntentPrediction(intent=intent, confidence=0.55, rationale="Heuristic fallback used because LLM access was unavailable.")


def classify_intent(query: str) -> IntentPrediction:
    try:
        result = classifier_agent.run_sync(query)
        return result.output
    except Exception as exc:  # pragma: no cover - defensive fallback for demo setup
        logger.warning("Falling back to heuristic classification: %s", exc)
        return _heuristic_classify(query)


def _history_to_text(history: list[dict[str, str]] | None) -> str:
    if not history:
        return "No prior conversation."

    lines: list[str] = []
    for turn in history[-6:]:
        role = turn.get("role", "user").title()
        content = turn.get("content", "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "No prior conversation."


def _usage_to_dict(usage: Any) -> dict[str, int] | None:
    if usage is None:
        return None
    payload: dict[str, int] = {}
    for field in ("input_tokens", "output_tokens", "requests"):
        value = getattr(usage, field, None)
        if isinstance(value, int):
            payload[field] = value
    return payload or None


def run_it_support_agent(query: str, history: list[dict[str, str]] | None = None) -> AgentExecutionResult:
    predicted_intent = classify_intent(query)
    retrieved_docs = retrieve_documents(query, top_k=3)
    deps = AgentDependencies(
        predicted_intent=predicted_intent.intent.value,
        retrieved_docs=retrieved_docs,
    )

    context_block = "\n\n".join(
        f"- {item.doc.title} [{item.doc.category.value}]: {item.doc.content}"
        for item in retrieved_docs
    ) or "No matching documents found."

    prompt = f"""
Conversation history:
{_history_to_text(history)}

Current user query:
{query}

Predicted intent:
{predicted_intent.intent.value} (confidence={predicted_intent.confidence:.2f})

Retrieved knowledge:
{context_block}
""".strip()

    result = support_agent.run_sync(prompt, deps=deps)
    usage = _usage_to_dict(result.usage())

    logger.info("Predicted intent: %s", predicted_intent.model_dump())
    logger.info("Retrieved documents: %s", [doc.doc.title for doc in retrieved_docs])
    logger.info("Selected tool: %s", deps.selected_tool)
    if deps.tool_result:
        logger.info("Tool result: %s", deps.tool_result)
    if usage:
        logger.info("Token usage: %s", usage)

    return AgentExecutionResult(
        response=result.output,
        trace=AgentDebugTrace(
            predicted_intent=predicted_intent,
            retrieved_documents=retrieved_docs,
            selected_tool=deps.selected_tool,
            tool_result=deps.tool_result,
            usage=usage,
        ),
    )
