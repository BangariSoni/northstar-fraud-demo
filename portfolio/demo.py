"""Read-only public scoring. No enterprise service or LLM imports."""

import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from threading import Lock

from src.data.pipeline import TYPES
from src.models.predict import Scorer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/paysim"
MAX_AMOUNT = 100_000_000.0
PRESETS = {"Everyday payment": 0, "Near threshold": 7, "Large withdrawal": 8}


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


class Demo:
    def __init__(self, folder=DATA):
        approved = read_json(ROOT / "release/manifest.json")["artifacts"]
        for name in ("pipeline.skops", "metadata.json", "demo_cases.json"):
            raw = (folder / name).read_bytes()
            if name.endswith(".json"):
                raw = raw.replace(b"\r\n", b"\n")
            if sha256(raw).hexdigest() != approved[name]:
                raise ValueError("Release file mismatch")
        self.scorer = Scorer(folder)
        self.lock = Lock()
        self.examples = read_json(folder / "demo_cases.json")

    def score(self, kind, step, amount):
        if kind not in TYPES or type(step) is not int or not 1 <= step <= 743:
            raise ValueError("Choose a PaySim type and an hour from 1 to 743.")
        if (
            type(amount) not in (int, float)
            or not isfinite(amount)
            or not 0 < amount <= MAX_AMOUNT
        ):
            raise ValueError("Enter a positive synthetic amount up to 100 million.")
        tx = {"type": kind, "step": step, "amount": amount}
        with self.lock:
            result = self.scorer.score(tx)
        return {
            **tx,
            "score": result["model_score"],
            "band": result["risk_level"],
            "threshold": result["threshold"],
        }
