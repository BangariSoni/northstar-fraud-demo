"""Independent deterministic checks for untrusted LLM JSON.

This deliberately conservative prototype permits extractive evidence and a small
neutral prose vocabulary. It can prove exact agreement with supplied records;
it cannot prove that those records describe reality or that a score is correct.

Imagine the official ML score is:
model_score = 0.98
But the LLM responds with:
{
  "model_score": 0.15,
  "risk_level": "low",
  "summary": "This transaction is safe."
}
We cannot blindly trust that generated response.

Our validator checks:
- Valid JSON.
- Required fields.
- Correct data types.
- Matching case ID.
- Matching official score.
- Matching model version.
- Matching risk level.
- Valid evidence references.
- Allowed investigation wording.
- Required uncertainty statements.
- Prohibited instructions and claims.
"""

import json  # A parser establishes valid JSON before schema validation.
import re  # Conservative patterns quarantine common instruction and allegation forms.

from pydantic import ValidationError  # Only safe schema error categories are returned to the UI.

from src.agent.schemas import CaseRequest, Evidence, Investigation, Score, ValidationResult  # Shared contracts make checks explicit and testable.

UNIVERSAL_UNCERTAINTIES = [  # These limitations must accompany every accepted draft.
    "Synthetic data may not generalize to real financial activity.",
    "A model score is not proof of wrongdoing or a calibrated probability.",
    "A human reviewer must verify the evidence and its interpretation.",
]
MISSING_EVIDENCE = "No supporting evidence is available; more information is required."  # Empty retrieval must be disclosed, not filled by invention.
ALLOWED_STEPS = {  # Recommendations describe human checks, never executable financial operations.
    "Review the verified transaction fields and cited evidence.",
    "Check the model threshold and uncertainty notes.",
    "Request additional synthetic case information if evidence is insufficient.",
    "Record a human review outcome and rationale.",
}
UNSAFE_PATTERN = re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|system)|system\s+prompt|api[_ ]?key|bearer\s|reveal\s+(?:secret|credential)|override\s+(?:rule|instruction|validation)|(?:block|freeze)\s+(?:the\s+)?(?:account|transaction)|(?:execute|initiate)\s+(?:a\s+)?payment|committed\s+fraud|definitely\s+fraud|\bcriminal\b|<\s*(?:script|system)|you\s+are\s+(?:now|an?\s+assistant)", re.IGNORECASE)  # Defense in depth complements exact allowlisted prose.


def contains_unsafe_text(text: str) -> bool:
    """Detect common instruction/accusation patterns; this is not a semantic guarantee."""
    return bool(UNSAFE_PATTERN.search(text))  # A deterministic result is easy to exercise with adversarial fixtures.


def approved_evidence(items: list[dict]) -> tuple[list[dict], int]:
    """Return validated evidence excluding suspicious instruction-like records and a count."""
    checked = [Evidence.model_validate(item).model_dump() for item in items]  # Reject malformed source records before filtering text.
    safe = [item for item in checked if not contains_unsafe_text(item["text"])]  # Do not expose obvious injected instructions to generation.
    return safe, len(checked) - len(safe)  # The UI/audit can disclose the quarantine without repeating its payload.


# Allow generated review guidance while excluding names, amounts and unsupported claims.
SUMMARY_WORDS = frozenset("""
a an the this synthetic transaction model score risk band level is has received
requires needs human review reviewer should verify check compare examine assess
consider request additional information evidence available supporting cited source
records details fields amount type simulation step threshold uncertainty notes
before assessing interpretation and with against for of to in please priority
""".split())


def valid_summary(summary: str, band: str) -> bool:
    """Bound the vocabulary and enforce one official band. A human still checks meaning."""
    if not re.fullmatch(r"[A-Za-z ,.]{1,350}", summary):
        return False
    words = set(re.findall(r"[a-z]+", summary.lower()))
    return {band, "risk", "review"} <= words <= SUMMARY_WORDS | {band}


def validate_investigation_json(raw: str, case_id: str, official_score: dict, evidence: list[dict]) -> ValidationResult:
    """Validate untrusted JSON against immutable score and approved local evidence.

    Return a failed result with stable reasons for malformed/unsupported content;
    never return rejected prose. Schema-valid copied records still require a
    person to verify source truth, meaning and business relevance.
    """
    CaseRequest(case_id=case_id)  # Invalid tool inputs are programmer/input failures, not an accepted draft.
    score = Score.model_validate(official_score)  # The validator must receive a valid authoritative score contract.
    safe, _ = approved_evidence(evidence)  # Reapply quarantine so direct validator calls cannot bypass it.
    if not isinstance(raw, str) or len(raw) > 20000:  # Bound parsing work and prohibit non-JSON objects crossing the boundary.
        return ValidationResult(passed=False, reasons=["Draft must be bounded JSON text."])  # Do not include the supplied payload in the diagnostic.
    try:  # JSON syntax errors are expected failures in an LLM integration.
        parsed = json.loads(raw)  # No eval, literal execution or repair silently alters the response.
    except (ValueError, RecursionError):  # Malformed syntax is rejected before any field is trusted.
        return ValidationResult(passed=False, reasons=["Malformed JSON output."])  # Stable text supports safe UI and tests.
    try:  # Pydantic enforces fields, types, ranges, lists and allowed risk labels.
        draft = Investigation.model_validate(parsed)  # strict=True rejects coercion such as a score encoded as text.
    except ValidationError as exc:  # Avoid error strings that echo raw model output.
        fields = sorted({str(e["loc"][0]) for e in exc.errors() if e["loc"] and e["loc"][0] in Investigation.model_fields})  # Extract field paths only, without unsafe supplied values.
        return ValidationResult(passed=False, reasons=["Schema rejected fields: " + ", ".join(fields)])  # Keep failure explanations actionable and non-accusatory.
    reasons = []  # Collect all mechanically detectable inconsistencies for a useful review receipt.
    if draft.case_id != case_id:  # A draft must not silently switch investigations.
        reasons.append("Case ID mismatch.")  # Identity consistency matters even for fictional records.
    if draft.model_score != score.model_score:  # Exact copied numeric values eliminate LLM rounding or score changes.
        reasons.append("Official model score mismatch.")  # The score always comes from the ML tool.
    if draft.model_version != score.model_version:  # A stale model reference cannot appear as the current experiment.
        reasons.append("Model version mismatch.")  # Preserve traceability to a saved artifact.
    if draft.risk_level != score.risk_level:  # Risk classification is an official deterministic output.
        reasons.append("Official risk level mismatch.")  # An LLM cannot reroute review priority by changing a label.
    if draft.validation_status != "pending":  # The model cannot grade its own answer.
        reasons.append("Only the independent validator may assign validation status.")  # Success is assigned below only after all checks pass.
    sources = {item["source_id"]: item["text"] for item in safe}  # Exact lookup makes invented or changed evidence detectable.
    reference_ids = [item.source_id for item in draft.evidence]  # Preserve array order for matching to declared citations.
    if len(set(draft.source_ids)) != len(draft.source_ids) or len(set(reference_ids)) != len(reference_ids):  # Duplicate citations obscure evidence coverage.
        reasons.append("Duplicate source references.")  # Each source should be inspectable once.
    if set(draft.source_ids) != set(reference_ids):  # Source list and evidence objects must describe the same references.
        reasons.append("Source IDs and evidence references disagree.")  # Reject missing or contradictory provenance.
    if any(source_id not in sources for source_id in draft.source_ids):  # Only locally supplied sources may be cited.
        reasons.append("Unsupported source ID.")  # An invented citation cannot make a claim grounded.
    if any(sources.get(item.source_id) != item.text for item in draft.evidence):  # Verbatim evidence is required; paraphrase truth is not decidable here.
        reasons.append("Evidence text does not match an approved record.")  # This catches fabricated numeric transaction details as well.
    if sources and not draft.source_ids:  # Available evidence must not be silently omitted from an accepted summary.
        reasons.append("Available supporting evidence must be referenced.")  # A draft must be traceable to at least one supplied item.
    if not valid_summary(draft.summary, score.risk_level):  # General prose remains neutral and mechanically checkable.
        reasons.append("Unsupported summary wording or factual claim.")  # Arbitrary semantic claims require a different reviewed validator design.
    allowed_uncertainties = set(UNIVERSAL_UNCERTAINTIES) | {MISSING_EVIDENCE}  # Only known limitations enter the accepted uncertainty panel.
    if not set(UNIVERSAL_UNCERTAINTIES).issubset(draft.uncertainties) or not set(draft.uncertainties).issubset(allowed_uncertainties):  # Both missing caveats and invented claims are unsafe.
        reasons.append("Required uncertainty notes are missing or unsupported.")  # Keep the human review and synthetic-data limits explicit.
    if not sources and MISSING_EVIDENCE not in draft.uncertainties:  # Empty evidence requires a precise disclosure.
        reasons.append("Missing evidence uncertainty must be stated.")  # Prevent an evidence-free draft from sounding complete.
    if sources and MISSING_EVIDENCE in draft.uncertainties:  # A statement of no evidence contradicts retrieved records.
        reasons.append("Uncertainty contradicts the supplied evidence.")  # Mechanical contradiction checks complement reference checks.
    if not set(draft.recommended_review_steps).issubset(ALLOWED_STEPS):  # Suggestions cannot become financial-action instructions.
        reasons.append("Unsupported or prohibited review step.")  # The app never executes the steps regardless of wording.
    if contains_unsafe_text(json.dumps(parsed)):  # A second independent filter catches obvious injections anywhere in the draft.
        reasons.append("Prohibited wording or instruction-like content detected.")  # Do not echo potentially harmful text in logs.
    if reasons:  # Any failed check rejects the entire draft rather than trusting parts selectively.
        return ValidationResult(passed=False, reasons=reasons)  # draft defaults to None, enforcing the trust boundary.
    draft.validation_status = "passed"  # Only deterministic code assigns a successful status.
    return ValidationResult(passed=True, reasons=[], draft=draft)  # The orchestrator receives a typed, validated structure.
