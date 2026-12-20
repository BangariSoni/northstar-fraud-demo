"""Versioned review policy shared by scalar inference and vectorized evaluation."""

POLICY_VERSION = "priority-v1"  # Persist alongside each new result so old decisions remain interpretable.


def is_priority(score, threshold: float):
    """Return a boolean or array mask, including every tie at the cutoff."""
    return score >= threshold  # Apply the same comparison to individual scores and evaluation batches.


def risk_band(score: float, threshold: float) -> str:
    """Keep the near-threshold indicator separate from queue priority."""
    if is_priority(score, threshold):
        return "high"
    return "medium" if score >= 0.8 * threshold else "low"
