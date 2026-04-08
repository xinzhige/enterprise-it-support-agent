from __future__ import annotations

import logging

import gradio as gr

from agent import run_it_support_agent


logger = logging.getLogger(__name__)


def _normalize_history(history: list[list[str]] | None) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for user_message, assistant_message in history or []:
        if user_message:
            normalized.append({"role": "user", "content": user_message})
        if assistant_message:
            normalized.append({"role": "assistant", "content": assistant_message})
    return normalized


def chat(message: str, history: list[list[str]] | None) -> str:
    result = run_it_support_agent(message, history=_normalize_history(history))
    response = result.response

    debug_footer = [
        "",
        "---",
        f"Intent: `{response.intent.value}`",
        f"Action: `{result.trace.selected_tool or 'answer_only'}`",
    ]
    if response.cited_documents:
        debug_footer.append("Sources: " + ", ".join(response.cited_documents))

    return response.answer + "\n" + "\n".join(debug_footer)


demo = gr.ChatInterface(
    fn=chat,
    title="IT Support Agent",
    description=(
        "Enterprise-style AI assistant demo built with Gradio, PydanticAI, and OpenAI. "
        "Ask about VPN access, password resets, PTO policy, payroll, or system status."
    ),
    examples=[
        "I can't access VPN from home.",
        "Please reset the password for user E10234.",
        "What's the PTO policy?",
        "Is email down right now?",
        "I need reimbursement rules for travel receipts.",
    ],
)


if __name__ == "__main__":
    logger.info("Starting Gradio app on http://127.0.0.1:7860")
    demo.launch()
