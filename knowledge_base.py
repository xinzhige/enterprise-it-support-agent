from __future__ import annotations

import re
from collections import Counter

from models import IntentLabel, KnowledgeDocument, RetrievedDocument


DOCUMENTS: list[KnowledgeDocument] = [
    KnowledgeDocument(
        doc_id="it_vpn_001",
        title="VPN Troubleshooting Guide",
        category=IntentLabel.IT_SUPPORT,
        keywords=["vpn", "remote", "connection", "timeout", "network", "access"],
        content=(
            "If VPN access fails, first confirm your internet connection, then verify the VPN client is updated. "
            "If you see a timeout error, restart the VPN client and reconnect. If the issue persists after two attempts, "
            "open an IT ticket with the error message and device type."
        ),
    ),
    KnowledgeDocument(
        doc_id="it_pwd_001",
        title="Password Reset Process",
        category=IntentLabel.IT_SUPPORT,
        keywords=["password", "reset", "login", "locked", "account", "credentials"],
        content=(
            "Employees can reset a password through the self-service identity portal. If the portal is unavailable or "
            "the account is locked, IT can trigger a temporary password reset after verifying the user's identifier."
        ),
    ),
    KnowledgeDocument(
        doc_id="it_email_001",
        title="Email Access Issues",
        category=IntentLabel.IT_SUPPORT,
        keywords=["email", "outlook", "mailbox", "login", "access"],
        content=(
            "For email access issues, verify that multifactor authentication is complete and that the mailbox is not over quota. "
            "If only one user is affected, reset credentials or create a support ticket. If many users are affected, check system status first."
        ),
    ),
    KnowledgeDocument(
        doc_id="it_mfa_001",
        title="MFA Enrollment Steps",
        category=IntentLabel.IT_SUPPORT,
        keywords=["mfa", "multifactor", "authenticator", "phone", "login"],
        content=(
            "To enroll in MFA, sign in to the identity portal, register an authenticator app, and verify a one-time code. "
            "If a user changed phones, IT should re-register the MFA device."
        ),
    ),
    KnowledgeDocument(
        doc_id="hr_pto_001",
        title="PTO Policy Overview",
        category=IntentLabel.HR_POLICY,
        keywords=["pto", "vacation", "leave", "time off", "holiday"],
        content=(
            "Full-time employees accrue paid time off each pay period. PTO requests should be submitted in the HR portal "
            "at least two business days in advance when possible. Manager approval is required."
        ),
    ),
    KnowledgeDocument(
        doc_id="hr_benefits_001",
        title="Benefits Enrollment Window",
        category=IntentLabel.HR_POLICY,
        keywords=["benefits", "enrollment", "health", "insurance", "open enrollment"],
        content=(
            "Benefits changes are allowed during open enrollment or after a qualifying life event. "
            "Employees must submit supporting documents within 30 days of the life event."
        ),
    ),
    KnowledgeDocument(
        doc_id="hr_remote_001",
        title="Remote Work Policy",
        category=IntentLabel.HR_POLICY,
        keywords=["remote", "hybrid", "work from home", "onsite", "policy"],
        content=(
            "Employees approved for hybrid or remote work must follow team attendance norms and maintain secure access to company systems. "
            "VPN use is required when accessing internal tools from public networks."
        ),
    ),
    KnowledgeDocument(
        doc_id="fin_expense_001",
        title="Expense Reimbursement Policy",
        category=IntentLabel.FINANCE,
        keywords=["expense", "reimbursement", "travel", "receipt", "finance"],
        content=(
            "Expense reports must be submitted within 30 days and include itemized receipts. "
            "Manager approval is required before Finance reimburses the claim."
        ),
    ),
    KnowledgeDocument(
        doc_id="fin_payroll_001",
        title="Payroll Schedule FAQ",
        category=IntentLabel.FINANCE,
        keywords=["payroll", "paycheck", "salary", "deposit", "finance"],
        content=(
            "Payroll is processed biweekly. Direct deposit updates should be completed at least five business days before payroll close."
        ),
    ),
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def retrieve_documents(query: str, top_k: int = 3) -> list[RetrievedDocument]:
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    query_counts = Counter(query_tokens)
    results: list[RetrievedDocument] = []

    for doc in DOCUMENTS:
        doc_tokens = _tokenize(f"{doc.title} {' '.join(doc.keywords)} {doc.content}")
        doc_counts = Counter(doc_tokens)
        matched = sorted({token for token in query_counts if token in doc_counts})
        score = sum(min(query_counts[token], doc_counts[token]) for token in matched)
        if score <= 0:
            continue
        results.append(
            RetrievedDocument(
                doc=doc,
                score=float(score),
                matched_keywords=matched,
            )
        )

    results.sort(key=lambda item: (item.score, len(item.matched_keywords)), reverse=True)
    return results[:top_k]
