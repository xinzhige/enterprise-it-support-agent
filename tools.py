from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import RunContext

from models import (
    CheckSystemStatusInput,
    CheckSystemStatusOutput,
    CreateTicketInput,
    CreateTicketOutput,
    ResetPasswordInput,
    ResetPasswordOutput,
    RetrievedDocument,
)


@dataclass
class AgentDependencies:
    predicted_intent: str
    retrieved_docs: list[RetrievedDocument] = field(default_factory=list)
    selected_tool: str | None = None
    tool_result: dict[str, Any] | None = None


SYSTEM_STATUS = {
    "vpn": CheckSystemStatusOutput(
        system_name="vpn",
        status="degraded",
        details="VPN gateway latency is elevated in the west region. Some users may see intermittent timeouts.",
    ),
    "email": CheckSystemStatusOutput(
        system_name="email",
        status="operational",
        details="Email services are healthy. No active incidents are reported.",
    ),
    "identity portal": CheckSystemStatusOutput(
        system_name="identity portal",
        status="maintenance",
        details="Identity portal is in scheduled maintenance for password workflows for the next 30 minutes.",
    ),
}


def reset_password(ctx: RunContext[AgentDependencies], user_id: str) -> ResetPasswordOutput:
    """Reset an employee password and return a temporary credential.

    Args:
        user_id: Employee or account identifier that needs a password reset.
    """

    request = ResetPasswordInput(user_id=user_id)
    temp_password = f"Temp-{random.randint(1000, 9999)}!"
    result = ResetPasswordOutput(
        user_id=request.user_id,
        status="success",
        temporary_password=temp_password,
        message=f"Password reset completed for {request.user_id}. User must change the temporary password at next login.",
    )
    ctx.deps.selected_tool = "reset_password"
    ctx.deps.tool_result = result.model_dump()
    return result


def create_ticket(ctx: RunContext[AgentDependencies], issue_type: str, description: str) -> CreateTicketOutput:
    """Create an IT help desk ticket for an unresolved issue.

    Args:
        issue_type: Short category for the reported issue.
        description: Concise description of the user's problem.
    """

    request = CreateTicketInput(issue_type=issue_type, description=description)
    ticket_id = f"INC-{random.randint(10000, 99999)}"
    result = CreateTicketOutput(
        ticket_id=ticket_id,
        issue_type=request.issue_type,
        status="open",
        eta_hours=4,
        message=f"Ticket {ticket_id} created for {request.issue_type}. Support should respond within 4 hours.",
    )
    ctx.deps.selected_tool = "create_ticket"
    ctx.deps.tool_result = result.model_dump()
    return result


def check_system_status(ctx: RunContext[AgentDependencies], system_name: str) -> CheckSystemStatusOutput:
    """Check whether a named business system currently has an outage or degraded service.

    Args:
        system_name: Name of the system to check, such as vpn, email, or identity portal.
    """

    request = CheckSystemStatusInput(system_name=system_name.lower().strip())
    result = SYSTEM_STATUS.get(
        request.system_name,
        CheckSystemStatusOutput(
            system_name=request.system_name,
            status="unknown",
            details="No monitoring record was found for that system name.",
        ),
    )
    ctx.deps.selected_tool = "check_system_status"
    ctx.deps.tool_result = result.model_dump()
    return result
