"""Typed contracts at every boundary, similar to validated C# request/response DTOs.

Pydantic validates values at runtime; Python type hints alone do not do that.
Unknown properties are rejected so accidental personal data does not silently enter.
"""

from typing import Literal  # Literal limits strings to a documented, testable vocabulary.

from pydantic import BaseModel, ConfigDict, Field  # Runtime validation replaces ad hoc dictionary checks.


class StrictModel(BaseModel):
    """Base DTO rejecting coercion, unknown fields, NaN, and infinity."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)  # Fail closed on ambiguous inputs.


class CaseRequest(StrictModel):
    """A bounded synthetic identifier; it is never interpolated into SQL."""

    case_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")  # Avoid paths, markup, and unbounded IDs.


class Transaction(StrictModel):
    """Approved synthetic transaction fields; labels are deliberately absent."""

    step: int = Field(ge=0)  # Simulation ordering must be a nonnegative integer.
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]  # Reject unknown transaction categories.
    amount: float = Field(ge=0)  # Negative or nonfinite amounts cannot be scored reliably.
    nameOrig: str | None = Field(default=None, pattern=r"^[CM][A-Za-z0-9_-]+$")  # Synthetic identifiers are context only.
    nameDest: str | None = Field(default=None, pattern=r"^[CM][A-Za-z0-9_-]+$")  # Restrict the expected simulator naming convention.
    oldbalanceOrg: float | None = Field(default=None, ge=0)  # Retain optional pre-event context without modelling it.
    newbalanceOrig: float | None = Field(default=None, ge=0)  # Post-event balance is never a scoring predictor.
    oldbalanceDest: float | None = Field(default=None, ge=0)  # Missing recipient context remains explicitly absent.
    newbalanceDest: float | None = Field(default=None, ge=0)  # Optional evidence does not imply availability before a payment.


class Evidence(StrictModel):
    """One approved local record, whose text remains untrusted instructions."""

    source_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")  # Stable IDs support exact reference checking.
    text: str = Field(min_length=1, max_length=1200)  # Bound prompt size and retain human-readable provenance.


class Score(StrictModel):
    """Official model output copied by, but never calculated by, the LLM."""

    model_score: float = Field(ge=0, le=1)  # Classifier output is a score, not proof or guaranteed calibration.
    risk_level: Literal["low", "medium", "high"]  # UI and validator share the same risk vocabulary.
    threshold: float = Field(ge=0, le=1.0000001)  # A threshold slightly above one can represent no reviewed cases.
    model_name: str = Field(min_length=1, max_length=100)  # Identify the actual trained estimator.
    model_version: str = Field(min_length=1, max_length=150)  # Prevent summaries drifting from the scored model.
    trained_at: str = Field(min_length=1, max_length=100)  # Surface the training timestamp for reviewers.
    dataset_kind: str = Field(min_length=1, max_length=100)  # Keep fixture demonstrations distinct from PaySim runs.


class Investigation(StrictModel):
    """Required instructor JSON fields with conservative size limits."""

    case_id: str = Field(min_length=1, max_length=64)  # Checked against the requested case after parsing.
    risk_level: Literal["low", "medium", "high"]  # Invalid risk labels fail schema validation.
    model_score: float = Field(ge=0, le=1)  # Compared to the official tool output, not trusted independently.
    model_version: str = Field(min_length=1, max_length=150)  # Compared exactly to the scoring result.
    evidence: list[Evidence] = Field(max_length=20)  # Every copied item must match its approved source.
    summary: str = Field(min_length=1, max_length=1500)  # Accepted prose uses the controlled policy in validators.
    uncertainties: list[str] = Field(min_length=1, max_length=10)  # A draft must expose uncertainty.
    recommended_review_steps: list[str] = Field(min_length=1, max_length=10)  # Only review tasks, never financial actions.
    source_ids: list[str] = Field(max_length=20)  # References must agree with the evidence array.
    validation_status: Literal["pending", "passed", "failed"]  # Only the independent validator may assign passed.


class ValidationResult(StrictModel):
    """Fail-closed validator output; rejected text is not returned as a draft."""

    passed: bool  # A separate deterministic decision controls workflow progression.
    reasons: list[str]  # Reasons are stable codes/messages, never a raw exception containing a key.
    draft: Investigation | None = None  # Only validated structured content crosses the trust boundary.


class AuditEvent(StrictModel):
    """A bounded append-only local event, not a general filesystem-writing tool."""

    case_id: str = Field(min_length=1, max_length=64)  # Link events to one synthetic investigation.
    state: str = Field(min_length=1, max_length=40)  # Capture the state observed when the event was written.
    actor: str = Field(min_length=1, max_length=80)  # Distinguish orchestrator, tool and human actions.
    action: str = Field(min_length=1, max_length=100)  # Machine-readable actions make audit filtering simple.
    result: dict = Field(default_factory=dict)  # A factory gives each instance its own mutable dictionary.
    event_key: str = Field(min_length=1, max_length=200)  # Unique keys make repeated audit writes idempotent.


class AuditReceipt(StrictModel):
    """Confirmation returned by the audit-writing callable tool."""

    event_id: int = Field(ge=1)  # SQLite's monotonic identifier records the stored event.
    stored: bool = True  # Existing idempotent events also count as durably stored.
