"""Validate synthetic tables, audit a whole CSV in chunks, and split reproducibly.

Only data from the approved PaySim source or the labelled local fixture may be
used. Schema checks reduce mistakes; they cannot prove that a record is synthetic.

**Instead of loading an unlimited amount of data into memory and hoping the machine can handle it, 
the implementation processes the source in chunks and creates a reproducible modelling sample.**

| Excluded column | Reason |
|---|---|
| `isFraud` | Contains the answer itself |
| `isFlaggedFraud` | Could introduce dependency on an existing rule |
| `nameOrig` | Potential identifier memorization |
| `nameDest` | Potential identifier memorization |
| Balance columns | Simulator behavior can create misleading prediction shortcuts |

 ** This is an important machine learning concept called data leakage prevention.**
"""

from collections import Counter  # Counters accumulate full-copy frequencies without retaining every row.
import hashlib  # SHA-256 fingerprints make the exact input copy identifiable.
from pathlib import Path  # Path objects avoid platform-specific string concatenation.
import numpy as np  # Arrays keep labels and row fingerprints compact during a full audit.
import pandas as pd  # Pandas reads CSV chunks and implements deterministic table operations.
from sklearn.model_selection import train_test_split  # Stratification preserves the rare-class proportion in each partition.

REQUIRED = ("step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud")  # The explicit schema prevents silently accepting unrelated data.
NUMERIC = ("step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")  # These columns must contain numeric values, not arbitrary text.
PREDICTORS = ("step", "type", "amount")  # An allowlist is safer than trying to enumerate every possible leakage field.
TYPES = {"PAYMENT", "CASH_IN", "CASH_OUT", "TRANSFER", "DEBIT"}  # Unknown training categories probably indicate a different dataset.
SEED = 42  # One documented default supports repeatable sampling and model comparison.

#	Identifies the exact dataset file
def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 of path; file errors propagate with their cause."""
    digest = hashlib.sha256()  # SHA-256 fingerprints content, not timestamps or filenames.
    with Path(path).open("rb") as handle:  # The context manager closes the file even if reading fails.
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):  # The sentinel form of iter stops when EOF returns empty bytes.
            digest.update(chunk)  # Incremental hashing bounds memory to one megabyte.
    return digest.hexdigest()  # Hex text is convenient to store in JSON metadata.

#	Checks columns, types and values
def validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a defensive copy after schema/value checks; raise ValueError on bad data.

    Missing amount/balance/type values remain missing for training-only imputation.
    A missing target, step or identifier cannot be safely inferred and is rejected.
    """
    missing = sorted(set(REQUIRED) - set(frame.columns))  # Compare names before indexing to provide a readable error.
    if missing:  # Reject absent required fields rather than silently inventing them.
        raise ValueError(f"Missing required columns: {missing}")  # The caller sees exactly which fields need repair.
    sensitive = [name for name in frame.columns if any(word in name.lower() for word in ("email", "phone", "address", "ssn", "iban", "cardnumber"))]  # A limited repository/data guard catches obvious personal-data columns.
    if sensitive:  # This is a conservative heuristic, not a guarantee that data has no personal information.
        raise ValueError(f"Sensitive-looking fields are not permitted: {sensitive}")  # Do not echo actual field contents.
    clean = frame.copy()  # Do not mutate the caller's DataFrame behind its back.
    for column in NUMERIC:  # Validate every numeric context field, even when excluded from the model.
        if not pd.api.types.is_numeric_dtype(clean[column]):  # Numeric strings are rejected so conversion cannot hide malformed input.
            raise ValueError(f"{column} must have a numeric dtype")  # Explain the schema contract directly.
        values = clean[column].dropna().to_numpy(dtype=float)  # Missing optional values are handled later inside the fitted pipeline.
        if not np.isfinite(values).all() or (values < 0).any():  # Infinity and negative amounts/balances have no accepted meaning here.
            raise ValueError(f"{column} contains non-finite or negative values")  # Stop before producing misleading features.
    if clean["step"].isna().any() or (clean["step"] % 1 != 0).any():  # Simulated time must be present and integral for time ordering.
        raise ValueError("step must contain non-missing integer simulation steps")  # Do not impute chronology.
    for column in ("isFraud", "isFlaggedFraud"):  # Target and rule output both use the documented binary domain.
        if clean[column].isna().any() or not clean[column].isin([0, 1]).all():  # Missing or non-binary labels would corrupt supervised learning.
            raise ValueError(f"{column} must contain only 0 and 1")  # Keep failure messages independent of sensitive row values.
    unknown = set(clean["type"].dropna().unique()) - TYPES  # Missing types are allowed, but unknown nonempty labels need investigation.
    if unknown:  # A typo must not silently become an apparently valid training category.
        raise ValueError(f"Unknown transaction categories: {sorted(unknown)}")  # Name only the unexpected categories.
    for column in ("nameOrig", "nameDest"):  # Identifiers are context only and must look like the approved simulator's schema.
        if clean[column].isna().any() or not clean[column].astype(str).str.fullmatch(r"[CM]\d+").all():  # Prefix-plus-digits rejects obvious names and emails.
            raise ValueError(f"{column} must use synthetic C/M numeric identifiers")  # This check is not proof of data origin.
    return clean  # Preserve missing optional inputs for training-only imputers.

#	Separates inputs and labels X and y
def predictors_and_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return independent X/y copies, excluding target, rule flag, IDs and all balances."""
    return frame.loc[:, list(PREDICTORS)].copy(), frame["isFraud"].astype(int).copy()  # Explicit projection prevents accidental label leakage.

#Creates training, validation and testing partitions
def split_data(frame: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Return disjoint stratified train/validation/test tables in a 60/20/20 ratio.
    Exact full-row duplicates are removed before partitioning so the same record
    cannot appear on both sides. Entity-disjoint evaluation is a separate question.

    Our actual modelling sample contains 250,000 transactions.

    | Partition | Percentage | Records | Purpose |
    |---|---:|---:|---|
    | Training | 60% | 150,000 | Learn model parameters |
    | Validation | 20% | 50,000 | Choose model settings and threshold |
    | Testing | 20% | 50,000 | Evaluate final performance |

    Think of these as:
    - Training — studying course material.
    - Validation — attempting mock interviews and improving.
    - Testing — attending the final interview.
    If we repeatedly use final interview answers to prepare, we lose an independent assessment of our knowledge.

    The same principle applies to ML models.
    """
    clean = validate_frame(frame).drop_duplicates()  # Remove repeated complete records, keeping the first observed occurrence.
    if clean["isFraud"].value_counts().min() < 5 or clean["isFraud"].nunique() != 2:  # Each split needs both classes for meaningful metrics.
        raise ValueError("At least five examples of each target class are required")  # Explain why a tiny dataset cannot be evaluated.
    train, held = train_test_split(clean, test_size=.4, stratify=clean["isFraud"], random_state=seed)  # Stratification avoids accidentally losing rare fraud examples.
    validation, test = train_test_split(held, test_size=.5, stratify=held["isFraud"], random_state=seed)  # Half of 40% gives validation/test shares of 20% each.
    return {"train": train, "validation": validation, "test": test}  # Named partitions reduce accidental train/test confusion.

#	Generates data quality statistics
def frame_profile(frame: pd.DataFrame) -> dict:
    """Return JSON-safe counts and diagnostics computed from this exact table."""
    q1, q3 = frame["amount"].quantile([.25, .75])  # IQR fences describe unusual amounts without removing potentially useful fraud examples.
    upper = float(q3 + 1.5 * (q3 - q1))  # The conventional fence is descriptive, not a fraud rule.
    return {  # Every value comes from loaded rows, never a memorized dataset statistic.
        "row_count": int(len(frame)), "column_count": int(len(frame.columns)),  # Distinguish records from total schema fields.
        "missing": {c: int(v) for c, v in frame.isna().sum().items()},  # Dictionary comprehensions map counts to field names.
        "dtypes": {c: str(v) for c, v in frame.dtypes.items()},  # Data types become portable strings in JSON.
        "exact_duplicate_rows": int(frame.duplicated().sum()),  # Full-row duplicates are not the same as repeated customer IDs.
        "target_counts": {str(k): int(v) for k, v in frame.isFraud.value_counts().items()},  # String keys satisfy JSON's object-key rules.
        "type_counts": {str(k): int(v) for k, v in frame.type.value_counts(dropna=False).items()},  # Include missing categories rather than hiding them.
        "amount_summary": {str(k): float(v) for k, v in frame.amount.describe().items()},  # Describe skew and extremes before deciding treatment.
        "amount_iqr_upper": upper, "amount_above_iqr": int((frame.amount > upper).sum()),  # Retain unusual values; log scaling reduces their leverage.
        "origin_unique": int(frame.nameOrig.nunique()), "destination_unique": int(frame.nameDest.nunique()),  # Identifier cardinality highlights memorization risk.
        "destination_zero_balance_fraction": float((frame.oldbalanceDest == 0).mean()),  # Zero balances may be simulator/missing-information artefacts.
    }

#Loads and processes the dataset
def load_paysim(path: Path, max_rows: int = 250000, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """Audit the complete CSV, then return a stratified modelling sample and full counts.

    Chunk validation bounds table memory. Compact label/hash arrays locate duplicate
    candidates; a second pass compares their complete records to eliminate hash
    collisions before dropping exact duplicates. No class is oversampled.
    """
    path = Path(path)  # Normalize strings to the Path API used by metadata helpers.
    if max_rows < 100:  # A meaningless resource cap should fail before reading a large file.
        raise ValueError("max_rows must be at least 100")  # Keep resource configuration errors understandable.
    labels, fingerprints = [], []  # Compact arrays retain only what global sampling/duplicate detection needs.
    missing, types, targets, steps = Counter(), Counter(), Counter(), Counter()  # Aggregate full-copy findings across chunks.
    dtypes, count = {}, 0  # Track parsed schema and the exact number of source records.
    for chunk in pd.read_csv(path, chunksize=250000):  # Read all rows but hold only a bounded portion at a time.
        checked = validate_frame(chunk)  # Reject invalid source data before sampling can hide it.
        missing.update({c: int(v) for c, v in checked.isna().sum().items()})  # Full-copy missing counts are exact sums.
        types.update(checked.type.fillna("MISSING").value_counts().to_dict())  # Account for unknown/missing categories explicitly.
        targets.update(checked.isFraud.value_counts().to_dict())  # Preserve actual source prevalence.
        steps.update(checked.step.value_counts().to_dict())  # Record full-copy simulation volume without keeping every transaction.
        dtypes.update({c: str(v) for c, v in checked.dtypes.items()})  # Record parsed field types from the validated chunks.
        labels.append(checked.isFraud.to_numpy(dtype=np.int8))  # Binary labels need only one byte each.
        fingerprints.append(pd.util.hash_pandas_object(checked[list(REQUIRED)], index=False).to_numpy())  # Hashing finds candidates; equality is checked separately.
        count += len(checked)  # Count loaded rows rather than quoting a source-page total.
    y = np.concatenate(labels) if labels else np.array([], dtype=np.int8)  # Concatenate once to avoid repeated array copying.
    if count == 0 or len(np.unique(y)) != 2:  # An empty or one-class file cannot support the required evaluation.
        raise ValueError("PaySim input must contain both target classes")  # Reject before training produces misleading metrics.
    hashes = np.concatenate(fingerprints)  # One 64-bit fingerprint per source row keeps duplicate detection bounded.
    _, inverse, frequencies = np.unique(hashes, return_inverse=True, return_counts=True)  # Count duplicate hashes across chunk boundaries.
    candidates = np.flatnonzero(frequencies[inverse] > 1)  # Only colliding/repeated rows need a full equality comparison.
    duplicate_indices = np.array([], dtype=int)  # The common no-duplicate case requires no extra data pass.
    if len(candidates):  # Verify equality because a hash collision must not delete an unrelated transaction.
        candidate_parts, offset = [], 0  # Maintain original CSV row positions throughout verification.
        for chunk in pd.read_csv(path, chunksize=250000):  # A bounded second pass recovers only candidate records.
            mask = np.isin(np.arange(offset, offset + len(chunk)), candidates)  # Identify candidate global row indices in this chunk.
            candidate_parts.append(chunk.loc[mask])  # Pandas preserves the source row index for later exclusion.
            offset += len(chunk)  # Advance to the next chunk's global position.
        candidate_frame = pd.concat(candidate_parts)  # This table usually contains very few rows.
        duplicate_indices = candidate_frame.index[candidate_frame.duplicated()].to_numpy()  # Only exact complete-row repeats are removed.
    eligible = np.setdiff1d(np.arange(count), duplicate_indices, assume_unique=True)  # Deduplicate before sampling and partitioning.
    if len(eligible) > max_rows:  # A resource cap is sampling, not class rebalancing.
        _, selected = train_test_split(eligible, test_size=max_rows, stratify=y[eligible], random_state=seed)  # Allocate the sample proportionally to each observed label.
    else:  # Small approved copies can be used in full.
        selected = eligible  # No unnecessary random subsampling is performed.
    selected.sort()  # Restoring source order makes saved row fingerprints and temporal checks easier to inspect.
    sample_parts, offset = [], 0  # Retain only selected rows during the final bounded reading pass.
    for chunk in pd.read_csv(path, chunksize=250000):  # Sampling is by original positions, not by taking the first rows.
        mask = np.isin(np.arange(offset, offset + len(chunk)), selected)  # Boolean selection avoids accidentally changing source prevalence.
        sample_parts.append(chunk.loc[mask])  # Keep source indices for reproducibility evidence.
        offset += len(chunk)  # Track the global row position for the next chunk.
    sample = pd.concat(sample_parts)  # The final modelling table is at most max_rows long.
    full = {"row_count": count, "column_count": len(REQUIRED), "missing": dict(missing), "dtypes": dtypes, "target_counts": {str(k): int(v) for k, v in targets.items()}, "type_counts": {str(k): int(v) for k, v in types.items()}, "step_counts": {str(k): int(v) for k, v in steps.items()}, "exact_duplicate_rows": int(len(duplicate_indices)), "all_rows_validated": True}  # Keep full-copy counters separate from sample summaries.
    return sample, {"source_file": path.name, "sha256": sha256_file(path), "full_copy": full, "sample": frame_profile(sample), "sampling": {"method": "stratified without replacement after exact deduplication", "seed": seed, "max_rows": max_rows, "selected_index_sha256": hashlib.sha256(selected.astype("int64").tobytes()).hexdigest()}}  # Record enough information to identify and reconstruct this experiment.
