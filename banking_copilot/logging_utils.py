from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .safety import mask_pii


def append_log(
    path: Path,
    question: str,
    answer: str,
    intent: str,
    escalated: bool = False,
    language: str = "English",
    conversation_id: str | None = None,
    event_type: str = "query",
    unresolved: bool = False,
    unresolved_reasons: list[str] | None = None,
    retrieval_score: float | None = None,
    retrieval_relevant: bool | None = None,
    retrieval_low_confidence: bool | None = None,
    llm_grounded: bool | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    item = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "question": mask_pii(question),
        "answer": mask_pii(answer),
        "intent": intent,
        "escalated": escalated,
        "language": language,
        "conversation_id": conversation_id,
        "event_type": event_type,
        "unresolved": unresolved,
        "unresolved_reasons": unresolved_reasons or [],
        "retrieval_score": retrieval_score,
        "retrieval_relevant": retrieval_relevant,
        "retrieval_low_confidence": retrieval_low_confidence,
        "llm_grounded": llm_grounded,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")
