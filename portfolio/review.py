"""Session-only human review of real, recorded synthetic investigations."""

import json
from datetime import UTC, datetime
from pathlib import Path

import streamlit as st

from portfolio.demo import read_json
from src.agent.state import validate_transition
from src.agent.validators import approved_evidence, validate_investigation_json

OPTIONS = {
    "Approve and close": "CLOSED",
    "Escalate": "ESCALATED",
    "Need more information": "NEEDS_MORE_INFORMATION",
}


def public_id(value):
    """Keep the version suffix shared with the original training and capture records."""
    prefix, sep, version = value.partition("-")
    if sep and version.startswith(("paysim-", "investigation-")):
        return "fraudlens-" + version
    return value


def verify_record(demo, case):
    """Tie the saved draft to the original case, evidence and freshly calculated score."""
    original = next(
        (item for item in demo.examples if item["case_id"] == case["case_id"]), None
    )
    if not original or original["transaction"] != case["transaction"]:
        raise ValueError("Transaction does not match intake")
    tx = original["transaction"]
    score = demo.score(tx["type"], tx["step"], tx["amount"])
    official = case["score"]
    metadata = demo.scorer.metadata
    if (
        any(
            official[k] != metadata[k]
            for k in (
                "model_version",
                "model_name",
                "trained_at",
                "dataset_kind",
                "threshold",
            )
        )
        or abs(score["score"] - official["model_score"]) > 1e-12
        or score["band"] != official["risk_level"]
    ):
        raise ValueError("Recorded score mismatch")
    evidence, removed = approved_evidence(case["evidence"])
    if removed or not evidence:
        raise ValueError("Evidence unavailable")
    if case["events"][-1]["state"] == "VALIDATION_REJECTED":
        return None
    if (
        case["events"][-1]["state"] != "HUMAN_REVIEW"
        or case["draft"]["validation_status"] != "passed"
    ):
        raise ValueError("Unverified review state")
    # Replay the independent checks from pending, never trust a stored pass flag alone.
    candidate = {**case["draft"], "validation_status": "pending"}
    validation = validate_investigation_json(
        json.dumps(candidate), case["case_id"], official, evidence
    )
    if not validation.passed:
        raise ValueError("Draft cannot be verified")
    return validation.draft


def decide(demo, case, choice, comment, prior):
    if (
        prior is not None
        or not verify_record(demo, case)
        or choice not in OPTIONS
        or len(comment) > 2000
    ):
        raise ValueError("Review unavailable")
    outcome = OPTIONS[choice]
    validate_transition(case["events"][-1]["state"], outcome)
    return {
        "outcome": outcome,
        "comment": comment,
        "timestamp": datetime.now(UTC).isoformat(),
    }


def audit_export(case, decision):
    events = list(case["events"])
    if decision:
        events.append(
            {
                "timestamp": decision["timestamp"],
                "actor": "demo_reviewer",
                "action": "human_review",
                "state": decision["outcome"],
            }
        )
    return {
        "case_id": case["case_id"],
        "scope": "recorded investigation + temporary session review",
        "model_version": public_id(case["score"]["model_version"]),
        "provider_model": case["model"],
        "prompt": public_id(case["prompt"]),
        "rejection_reasons": case.get("reasons", []),
        "events": events,
    }


def investigations(demo, records, latest):
    """Use one entry per case, preserving older attempts separately."""
    groups = {item["case_id"]: [] for item in demo.examples}
    for record in records:
        groups[record["case_id"]].append(record)
    tx = {k: latest[k] for k in ("type", "step", "amount")}
    for runs in groups.values():
        runs.sort(key=lambda record: record["events"][-1]["timestamp"])
    items = list(demo.examples)
    # Lead with a validated case for visitors opening the tab directly.
    items.sort(key=lambda item: (
        "draft" not in (groups[item["case_id"]] or [{}])[-1],
        -item["transaction"]["amount"],
    ))
    match = next((i for i, item in enumerate(items) if item["transaction"] == tx), None)
    if match is None:
        match = len(items)
        items.append({"case_id": "Your last score", "transaction": tx})
        groups["Your last score"] = []
    return items, groups, match


def review_panel(demo):
    st.subheader("Review a synthetic case")
    st.caption(
        "Choose an example or open your last score from Analyze transaction. Decisions stay in this session."
    )
    try:
        cases = read_json(Path(__file__).with_name("review_cases.json"))
        items, groups, match = investigations(demo, cases, st.session_state.latest)

        ready = sum(bool(runs and "draft" in runs[-1]) for runs in groups.values())
        st.caption(
            f"{len(demo.examples)} example transactions · {ready} available for review · "
            "Scroll inside the dropdown to see all cases."
        )

        def label(i):
            item = items[i]
            tx = item["transaction"]
            runs = groups[item["case_id"]]
            status = "Score only"
            if runs:
                status = "Review available" if "draft" in runs[-1] else "Draft rejected"
            return f"{tx['type']} · {tx['amount']:,.2f} · {status} · {item['case_id']}"

        follow = st.session_state.pop("follow_score", False)
        if follow:
            st.session_state.investigation = match
        if st.session_state.get("investigation", 0) >= len(items):
            st.session_state.investigation = 0
        index = st.selectbox(
            "Investigation", range(len(items)), format_func=label, key="investigation"
        )
        selected = items[index]
        runs = groups[selected["case_id"]]
        if not runs:
            tx = selected["transaction"]
            row = demo.score(tx["type"], tx["step"], tx["amount"])
            st.write(f"{tx['type']} · {tx['amount']:,.2f} simulated units · Hour {tx['step']}")
            st.write(f"{row['band'].title()} risk · Score {row['score']:.6f} · Threshold {row['threshold']:.6f}")
            st.info("Score only. There is no recorded draft for these inputs. Choose a case marked Review available to practice a decision.")
            return
        case = runs[-1]
        if len(runs) > 1:
            if follow:
                st.session_state["attempt-" + selected["case_id"]] = len(runs) - 1
            attempt = st.selectbox(
                "Draft attempt", list(reversed(range(len(runs)))),
                format_func=lambda i: public_id(runs[i]["prompt"]) + (" · latest" if i == len(runs)-1 else " · earlier"),
                key="attempt-" + selected["case_id"],
            )
            case = runs[attempt]
        draft = verify_record(demo, case)
    except (ValueError, KeyError, IndexError, TypeError, OSError):
        st.error(
            "The recorded case could not be verified against the current transaction, model or evidence. Review is disabled."
        )
        return
    cid = case["case_id"]
    key = f"decision-{cid}-{case['prompt']}"
    decision = st.session_state.get(key)
    tx = case["transaction"]
    score = case["score"]
    st.info(
        "Workflow state · "
        + (decision["outcome"] if decision else case["events"][-1]["state"])
    )
    a, b = st.columns(2)
    with a:
        st.markdown("**Verified transaction**")
        st.write(
            f"{tx['type']} · {tx['amount']:,.2f} simulated units · Hour {tx['step']}"
        )
        st.caption(
            f"{score['model_name']} · {public_id(score['model_version'])} · Trained {score['trained_at'][:10]}"
        )
    with b:
        st.markdown("**Review priority**")
        st.write(
            f"{score['risk_level'].title()} risk · Score {score['model_score']:.6f} · Threshold {score['threshold']:.6f}"
        )
        st.caption("Scored again with the fitted model. The original score matches.")
    st.markdown("**Supporting evidence**")
    for i, item in enumerate(case["evidence"]):
        st.markdown(f'<a id="record-source-{i}"></a>', unsafe_allow_html=True)
        st.text(item["source_id"] + " · " + item["text"])
    if draft:
        st.success(
            "Independent validation passed. Verify the meaning and evidence yourself."
        )
        st.subheader("AI draft for human review")
        st.caption(
            "Recorded from a real provider call for this case. No new request is made."
        )
        st.text(draft.summary)
        for i, item in enumerate(case["evidence"]):
            if item["source_id"] in draft.source_ids:
                st.markdown(f"[{item['source_id']}](#record-source-{i})")
        st.markdown("**Uncertainties**")
        for note in draft.uncertainties:
            st.text(note)
        st.markdown("**Suggested review steps**")
        for step in draft.recommended_review_steps:
            st.text(step)
        if decision:
            st.success(
                "Decision recorded · " + decision["outcome"].replace("_", " ").title()
            )
            if decision["comment"]:
                st.text(decision["comment"])
        else:
            st.caption(
                "Approve and close ends the case only. Never enter real personal or banking data."
            )
            with st.form(key + "-form"):
                choice = st.selectbox(
                    "Case outcome",
                    list(OPTIONS),
                    index=None,
                    placeholder="Choose a decision",
                )
                comment = st.text_area("Optional reviewer comment", max_chars=2000)
                if st.form_submit_button("Record decision", type="primary"):
                    if choice is None:
                        st.warning("Choose an outcome before submitting.")
                    else:
                        st.session_state[key] = decide(
                            demo, case, choice, comment, st.session_state.get(key)
                        )
                        st.rerun()
    else:
        st.error(
            "Validation failed. The draft is hidden and no decision can be recorded."
        )
        for reason in case["reasons"]:
            st.text(reason)
        st.write(
            "The wording check failed. The transaction alone cannot establish wrongdoing."
        )
    st.subheader("Audit trail")
    export = audit_export(case, decision)
    st.dataframe(export["events"], hide_index=True)
    st.download_button(
        "Download audit JSON",
        json.dumps(export, indent=2),
        file_name=cid + "-audit.json",
        mime="application/json",
        on_click="ignore",
    )
    st.caption(
        "The export excludes reviewer comments. A new session starts a fresh practice review."
    )
