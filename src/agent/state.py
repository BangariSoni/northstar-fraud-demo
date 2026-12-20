"""Explicit transition allowlist for the educational case lifecycle.

"""

REVIEW_OUTCOMES = {"CLOSED", "ESCALATED", "NEEDS_MORE_INFORMATION"}  # Only a recorded human decision can select these.
TERMINAL_STATES = REVIEW_OUTCOMES | {"FAILED", "VALIDATION_REJECTED"}  # A terminal case is immutable through workflow APIs.
ALLOWED_TRANSITIONS = {  # The orchestrator follows this table; an LLM cannot choose a destination.
    "RECEIVED": {"SCORED", "FAILED"},  # Scoring must succeed before evidence is retrieved.
    "SCORED": {"EVIDENCE_READY", "FAILED"},  # Missing evidence is an explicit successful empty retrieval.
    "EVIDENCE_READY": {"DRAFTED", "VALIDATION_REJECTED", "FAILED"},  # Malformed JSON can be rejected before a parseable draft exists.
    "DRAFTED": {"VALIDATED", "VALIDATION_REJECTED", "FAILED"},  # A draft cannot bypass independent validation.
    "VALIDATED": {"HUMAN_REVIEW", "FAILED"},  # Every accepted case requires a person, regardless of risk score.
    "HUMAN_REVIEW": REVIEW_OUTCOMES,  # Final statuses are review outcomes, never payment decisions.
    **{state: set() for state in TERMINAL_STATES},  # A comprehension assigns no outgoing edges to final states.
}


def validate_transition(current: str, target: str) -> None:
    """Raise ValueError for an unknown or disallowed state transition."""
    if target not in ALLOWED_TRANSITIONS.get(current, set()):  # Unknown current states also fail closed.
        raise ValueError(f"Invalid state transition: {current} -> {target}")  # Return a safe, actionable diagnostic.
