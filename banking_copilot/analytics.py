from __future__ import annotations

import json
import re
from pathlib import Path

from .safety import mask_pii


_LABELED_PERSONAL_FIELD = re.compile(
    r"\b(?:my\s+)?(?:full\s+)?(?:name|address|date\s+of\s+birth|birth\s+date|DOB)\s*(?:is|:|=)\s*[^,.;!?]+",
    re.I,
)
_NAMED_PERSON = re.compile(
    r"\b(?:customer|account\s+holder|person|user)\s+named\s+[A-Za-z][A-Za-z'-]{2,}(?:\s+[A-Za-z][A-Za-z'-]{2,}){0,2}\b|"
    r"\b(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?\b",
    re.I,
)
_PERSON_POSSESSIVE = re.compile(r"\b([A-Za-z][A-Za-z'-]{2,})'s(?=\s+(?:account|balance|transaction|card|loan|payment|phone|email|address|statement|details?))", re.I)
_CAPITALIZED_WORD = re.compile(r"\b[A-Z][a-z]{2,}\b")
_ALL_CAPS_WORD = re.compile(r"\b[A-Z]{3,24}\b")
_COMMON_WORDS = {
    "How", "What", "When", "Where", "Why", "Who", "Which", "Can", "Could", "Would", "Should", "Does", "Do", "Did", "Is", "Are", "My", "Your", "I", "Please", "Tell", "Show", "Help", "Need", "Want", "SBI", "YONO", "UPI", "ATM", "IFSC", "Aadhaar", "PAN", "OTP", "PIN", "CVV", "NEFT", "RTGS", "IMPS", "English", "Telugu", "Card", "Bank", "Account", "Transfer", "Balance", "Statement", "Statements", "Transaction", "Payment", "Loan", "Debit", "Credit", "Money", "Contact", "Number", "Block", "Lost", "Fraud", "Branch", "Mobile", "Support", "History", "Update", "Change", "Personal", "Details", "Received", "Receive", "Depositor", "Rights", "Cheque", "Checkbook", "Book", "New", "The", "A", "An", "To", "On", "From", "After", "Online", "App", "Service", "Services",
}


def safe_analytics_question(question: str) -> str:
    """Return a privacy-scrubbed query label suitable for an aggregate dashboard."""
    # Telugu and other non-Latin queries may contain names the local regexes cannot identify safely.
    if any(ord(char) > 127 for char in question):
        return "[Non-English question hidden for privacy]"
    value = mask_pii(question)
    value = _LABELED_PERSONAL_FIELD.sub(lambda m: m.group(0).split(":")[0].split("=")[0].split(" is")[0] + " [REDACTED]", value)
    value = _NAMED_PERSON.sub("[NAME]", value)
    value = _PERSON_POSSESSIVE.sub(lambda m: m.group(0) if m.group(1).casefold() in {"bank", "customer", "account", "company", "sbi"} else "[NAME]'s", value)
    # Suppress leftover numbers, including dates and unlabelled account-like values.
    value = re.sub(r"(?<!\w)\+?\d[\d ()/-]{2,}\d(?!\w)|\b\d+\b", "[NUMBER]", value)
    value = _CAPITALIZED_WORD.sub(lambda m: m.group(0) if m.group(0) in _COMMON_WORDS else "[NAME]", value)
    value = _ALL_CAPS_WORD.sub(lambda m: m.group(0) if m.group(0) in _COMMON_WORDS else "[NAME]", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value[:240] or "[Question hidden for privacy]"


def record_timestamp(record: dict):
    from datetime import datetime, timezone

    raw = record.get("timestamp_utc")
    if not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
    except ValueError:
        return None


def is_handoff_record(record: dict) -> bool:
    return (
        record.get("event_type") == "handoff"
        or bool(record.get("escalated"))
        or str(record.get("question", "")).strip().casefold() == "human handoff"
    )


def is_query_record(record: dict) -> bool:
    if is_handoff_record(record):
        return False
    if record.get("event_type") == "query":
        return True
    return bool(record.get("question"))


def unresolved_reasons(record: dict) -> list[str]:
    reasons = record.get("unresolved_reasons")
    if isinstance(reasons, list) and reasons:
        return [str(reason) for reason in reasons]
    inferred: list[str] = []
    answer = str(record.get("answer", "")).casefold()
    if "couldn’t find an answer" in answer or "couldn't find an answer" in answer:
        inferred.append("no_relevant_document")
    if "intent uncertain:" in answer:
        inferred.append("low_intent_confidence")
    elif not record.get("event_type"):
        match = re.search(r"\((\d+)% confidence\)", answer)
        if match and int(match.group(1)) < 50:
            inferred.append("low_intent_confidence")
    if "extractive answer" in answer or "ollama model was unavailable" in answer:
        inferred.append("llm_no_grounded_answer")
    if not record.get("event_type") and not inferred and "intent:" in answer:
        # Older chats lack explicit retrieval labels; absence of a source citation is not enough to infer failure.
        return []
    return inferred


def load_conversation_logs(path: Path) -> tuple[list[dict], int]:
    """Load valid JSONL records and report how many malformed lines were skipped."""
    if not path.exists():
        return [], 0
    records: list[dict] = []
    malformed = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if isinstance(record, dict):
                records.append(record)
            else:
                malformed += 1
        except json.JSONDecodeError:
            malformed += 1
    return records, malformed
