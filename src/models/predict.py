"""Load only this project's allowlisted model types and score synthetic transactions."""

from src.models.policy import risk_band

import json  # Metadata is declarative text rather than executable serialization.
from pathlib import Path  # Portable model-directory resolution supports local deployment.
import numpy as np  # Finite/range checks defend against corrupted model outputs.
import pandas as pd  # Column names preserve the training-time feature contract.
import skops.io as sio  # skops avoids blindly executing pickle payloads.
from src.data.pipeline import PREDICTORS, TYPES, sha256_file  # Shared policies prevent training/serving feature drift.
from src.models.evaluate import bounded_scores  # Reuse identical score clipping for validation and live routing.

ALLOWED_CUSTOM_TYPES = {"src.features.pipeline.TransactionFeatures", "numpy.dtype", "sklearn.tree._tree.Tree"}  # Explicitly allow the reviewed transformer, NumPy dtype descriptors and sklearn forest trees; never trust a file-provided list.


def load_pipeline(path: Path):
    """Load a local skops pipeline only when every custom type is explicitly allowed."""
    unknown = set(sio.get_untrusted_types(file=path))  # Inspect the archive before deserializing it.
    if not unknown <= ALLOWED_CUSTOM_TYPES:  # A malicious or unexpected class must not gain execution privileges.
        raise ValueError("Model artifact contains unapproved types")  # Hide unnecessary archive internals in the public error.
    return sio.load(path, trusted=list(ALLOWED_CUSTOM_TYPES))  # The fixed allowlist is code-owned, never file-owned.


class Scorer:
    """Load a saved pipeline and metadata; return review scores, never financial actions."""

    def __init__(self, artifact_dir: Path):
        """Load artifact_dir/pipeline.skops; raise on missing, changed or unsafe files."""
        folder = Path(artifact_dir)  # Normalize the injected configuration into a portable path.
        self.metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))  # Show exactly the training provenance saved by the experiment.
        path = folder / "pipeline.skops"  # Model and preprocessing are serialized together to prevent manual serving transformations.
        if self.metadata.get("pipeline_sha256") != sha256_file(path):  # A hash detects accidental corruption; it is not a signature against a malicious local owner.
            raise ValueError("Model artifact integrity check failed")  # Do not silently score using mismatched metadata.
        self.pipeline = load_pipeline(path)  # Only approved classes can be restored.

    def score(self, transaction: dict) -> dict:
        """Score one synthetic transaction with required step/type/amount fields.

        Unknown categories, negative amounts and non-finite values raise ValueError.
        All additional fields, including labels and balances, are ignored by design.
        """
        if not set(PREDICTORS) <= set(transaction):  # Validate presence before indexing for readable errors.
            raise ValueError("Transaction requires step, type and amount")  # Avoid exposing any supplied record content.
        step, amount = transaction["step"], transaction["amount"]  # Use only pre-event fields from the declared allowlist.
        if isinstance(step, bool) or isinstance(amount, bool) or not isinstance(step, (int, float)) or not isinstance(amount, (int, float)):  # Booleans are Python integers but are not meaningful transaction measurements.
            raise ValueError("Step and amount must be numeric")  # Type validation prevents coercion from hiding bad input.
        if not np.isfinite([step, amount]).all() or step < 0 or amount < 0 or step != int(step):  # Time ordering and amount values must have valid domains.
            raise ValueError("Invalid transaction numerical values")  # Reject before preprocessing can propagate infinities.
        if transaction["type"] not in TYPES:  # Serving uses the approved simulator category set.
            raise ValueError("Unknown transaction category")  # Unsupported inputs need investigation rather than a guessed mapping.
        frame = pd.DataFrame([{name: transaction[name] for name in PREDICTORS}])  # Explicitly omit the target, identifiers and every balance.
        score = float(bounded_scores(self.pipeline.predict_proba(frame)[:, 1])[0])  # Column one is the learned label-1 score, not a guarantee of calibrated probability.
        threshold = float(self.metadata["threshold"])  # Use the validation-selected threshold saved with this model version.
        risk = risk_band(score, threshold)  # Near-threshold cases receive visible uncertainty-oriented triage.
        return {key: self.metadata[key] for key in ("model_name", "model_version", "trained_at", "dataset_kind")} | {"model_score": score, "threshold": threshold, "risk_level": risk}  # Return factual scoring context for independent LLM validation.
