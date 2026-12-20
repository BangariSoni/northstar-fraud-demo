"""Run from the project root with python -m streamlit run portfolio/app.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st

from portfolio.demo import DATA, MAX_AMOUNT, PRESETS, TYPES, Demo
from portfolio.review import review_panel

st.set_page_config(
    page_title="FraudLens AI · Transaction risk assessment",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def load_model(release_manifest: bytes):
    """Refresh cached model metadata when a new release changes the artifact pins."""
    return Demo()


@st.cache_data
def validation_curve():
    frame = pd.read_csv(DATA / "random_forest_validation_thresholds.csv")
    return frame.iloc[:: max(1, len(frame) // 500)]


def show_result(row):
    score, cutoff = row["score"], row["threshold"]
    color = {"high": "#ffb694", "medium": "#ffdb86", "low": "#7ee7cb"}[row["band"]]
    gap = score - cutoff
    label = "Priority review" if gap >= 0 else "Standard review"
    # Only model outputs and validated numeric or enumerated fields enter this markup.
    st.html(f"""
    <section style="background:#102f36;color:#f3faf9;padding:26px;border-radius:18px">
      <div style="color:#a6c8c8;font:600 12px monospace;letter-spacing:1px">LAST SCORED · {row["type"]} · HOUR {row["step"]}</div>
      <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap">
       <strong style="font-size:clamp(36px,5vw,58px);letter-spacing:-2px">{score:.4f}</strong>
       <span style="font-size:16px;color:{color};font-weight:700">{row["band"].upper()} RISK</span></div>
      <div style="height:11px;background:#396065;border-radius:10px;position:relative;margin:22px 0 12px">
       <div style="height:100%;width:{score * 100}%;border-radius:10px;background:{color}"></div>
       <span style="position:absolute;left:{cutoff * 100}%;top:-8px;height:27px;border-left:3px solid white"></span>
      </div>
      <div style="display:flex;justify-content:space-between;color:#b4d0ce;font:13px monospace"><span>0</span><span>Threshold {cutoff:.4f}</span><span>1</span></div>
      <div style="font-size:23px;font-weight:650;margin:24px 0 4px">{label}</div>
      <div style="color:#cde2df">Amount {row["amount"]:,.2f} · {abs(gap):.4f} {"above" if gap > 0 else "below" if gap < 0 else "at"} cutoff</div>
    </section>""")
    st.caption(
        "The score ranks review priority. It is not a calibrated fraud probability. No payment or account action is taken."
    )


def open_review():
    st.session_state.workspace = "Case review"
    st.session_state.follow_score = True


def lab(demo):
    left, right = st.columns([1, 1], gap="large")
    with left:
        presets = dict(PRESETS)
        for i, item in enumerate(demo.examples):
            if i not in PRESETS.values():
                tx = item["transaction"]
                presets[f"{tx['type']} · {tx['amount']:,.2f} · Hour {tx['step']}"] = i
        preset = st.selectbox("Start with a synthetic example", list(presets), index=1)
        example = demo.examples[presets[preset]]["transaction"]
        if st.session_state.get("preset_name") != preset:
            st.session_state.preset_name = preset
            st.session_state.kind = example["type"]
            st.session_state.hour = example["step"]
            st.session_state.value = float(example["amount"])
            st.session_state.latest = demo.score(
                example["type"], example["step"], example["amount"]
            )
        with st.form("transaction"):
            kind = st.selectbox("Transaction type", sorted(TYPES), key="kind")
            amount = st.number_input(
                "Amount in simulated units",
                min_value=0.01,
                max_value=MAX_AMOUNT,
                step=1000.0,
                key="value",
                format="%.2f",
            )
            step = st.number_input(
                "Simulation hour", min_value=1, max_value=743, step=1, key="hour"
            )
            submit = st.form_submit_button(
                "Analyze transaction", type="primary", width="stretch"
            )
        if submit:
            try:
                row = demo.score(kind, step, amount)
            except ValueError as err:
                st.error(str(err))
            else:
                st.session_state.latest = row
                st.session_state.comparisons = [
                    row,
                    *st.session_state.get("comparisons", []),
                ][:5]
    with right:
        show_result(st.session_state.latest)
        st.markdown("**Try a comparison**")
        st.write(
            "Keep the amount and hour fixed. Change CASH_OUT to PAYMENT and score again. Compare the results below to see how the transaction type affects this example."
        )
    st.button("Open last score in Case review", key="go_review", on_click=open_review)
    st.caption(
        "A matching example opens its investigation. Custom scores open a summary without an AI draft."
    )
    history = st.session_state.get("comparisons", [])
    if history:
        st.subheader("Your last five submissions")
        st.dataframe(
            pd.DataFrame(history).drop(columns="threshold").rename(columns=str.title),
            hide_index=True,
            column_config={"Score": st.column_config.NumberColumn(format="%.5f")},
        )
        if st.button("Clear comparisons"):
            st.session_state.comparisons = []
            st.rerun()
    with st.expander("How does the model use these inputs?"):
        st.write(
            "The fitted pipeline transforms the amount on a log scale, encodes the transaction category and represents the daily cycle using sine and cosine. A 100-tree Random Forest scores the transformed row. Account IDs, balances and fraud labels are excluded."
        )
        st.write(
            "Scores at or above the validation cutoff receive high priority. Scores from 80% of the cutoff up to the cutoff are medium risk. Lower scores are low risk. Only the high band enters the priority queue."
        )


def performance(demo):
    table = pd.read_csv(DATA / "model_comparison.csv").set_index("model")
    rf = table.loc["random_forest"]
    if abs(rf.threshold - demo.scorer.metadata["threshold"]) > 1e-12:
        st.error("Evaluation threshold does not match the model.")
        return
    st.subheader("What did the classifier catch?")
    st.caption("Held-out test · 50,000 synthetic transactions · 64 labelled frauds. Your scores and practice decisions do not change these results.")
    cols = st.columns(4)
    for col, name, value in zip(
        cols,
        ["Recall", "Precision", "False alerts", "Missed frauds"],
        [f"{rf.recall:.2%}", f"{rf.precision:.2%}", f"{rf.fp:,.0f}", f"{rf.fn:.0f}"],
    ):
        col.metric(name, value)
    st.write(
        f"The model caught {rf.tp:.0f} of {rf.tp + rf.fn:.0f} frauds. Roughly {(rf.tp + rf.fp) / rf.tp:.0f} alerts needed review per detected fraud. The false-alert volume is why a human must assess the evidence."
    )
    st.markdown("**Confusion matrix · rows show actual labels**")
    st.table(
        pd.DataFrame(
            {
                "Priority": [int(rf.tp), int(rf.fp)],
                "Standard": [int(rf.fn), int(rf.tn)],
            },
            index=["Fraud", "Legitimate"],
        )
    )
    st.markdown("**Model comparison · held-out test**")
    comparison = table.loc[
        ["majority_baseline", "logistic_regression", "neural_network", "random_forest"],
        ["recall", "precision", "f1", "average_precision", "review_fraction"],
    ]
    comparison.index = [
        "Majority baseline",
        "Logistic regression",
        "Neural network",
        "Random Forest",
    ]
    comparison.columns = [
        "Recall",
        "Precision",
        "F1",
        "Average precision",
        "Priority share",
    ]
    st.table(comparison.map(lambda v: f"{v:.2%}"))
    st.subheader("Precision and recall as the threshold changes")
    st.caption(
        "Validation set · sampled thresholds · hover for values. The table above uses separate test data."
    )
    chart = (
        alt.Chart(validation_curve())
        .mark_line(color="#108675", strokeWidth=2.5)
        .encode(
            x=alt.X("recall:Q", axis=alt.Axis(format="%"), title="Recall"),
            y=alt.Y("precision:Q", axis=alt.Axis(format="%"), title="Precision"),
            order="threshold:Q",
            tooltip=["threshold", "precision", "recall", "review_fraction"],
        )
    )
    st.altair_chart(chart.properties(height=280), width="stretch")
    st.write(
        "The validation rule favored recall while limiting priority flags to 10% of transactions. The model and threshold were selected before the test. A random split can share simulation periods. Performance on future real payments is unknown."
    )


st.html("""<div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;align-items:center;border-bottom:1px solid #9eafac66;padding-bottom:16px">
<b style="font-size:19px;letter-spacing:0.4px">✦ FraudLens AI</b>
<span style="font:600 12px monospace;background:#d8f4eb;color:#125749;padding:7px 12px;border-radius:30px">LIVE ML · SYNTHETIC DATA</span></div>""")
st.title("Transaction risk assessment")
st.write(
    "Educational prototype · Synthetic payments only. A risk score or AI draft is not proof of wrongdoing. No financial actions are available."
)
try:
    model = load_model((Path(__file__).resolve().parents[1] / "release/manifest.json").read_bytes())
except (OSError, ValueError, KeyError, ImportError):
    st.error("The verified model could not be loaded. Scoring is unavailable.")
    st.stop()
score_tab, review_tab, results_tab = st.tabs(
    ["Analyze transaction", "Case review", "System performance"],
    key="workspace", on_change="rerun",
)
with score_tab:
    lab(model)
with review_tab:
    review_panel(model)
with results_tab:
    performance(model)

st.caption(
    "Synthetic examples adapted from [PaySim by Edgar Lopez-Rojas](https://www.kaggle.com/datasets/ealaxi/paysim1) "
    "under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). "
    "The examples retain transaction type, amount and hour. Scores and review drafts were added for this demo."
)
