"""Evaluate the assistant against a fixed question set.

Each case states the tool the answer must use and the facts it must contain.
Expected facts are computed from the same exported data at eval time, so the
set never goes stale when the pipeline is re-run. Three checks per case:

- routing:   the expected tool was called (or no tool, for out-of-scope cases)
- facts:     each expected number appears in the answer, allowing rounding
- grounding: every number in the answer can be traced to a tool result (for method
             questions, the retrieved document passages)
             (or to the question itself); this catches invented numbers

Run:  make eval-assistant   (needs GEMINI_API_KEY). Writes results/assistant_eval.json.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from promo_api import assistant
from promo_api.store import Store, get_store

NOT_COVERED = (
    "not cover|doesn't cover|don't cover|do not cover|not in the|no information|"
    "not documented|not specified|not mention|isn't covered|aren't covered|not available"
)
NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?")


@dataclass
class Case:
    id: str
    question: str
    tool: str | None  # None: must not call a tool; "a|b": either tool is acceptable
    facts: list[float] = field(default_factory=list)  # as they should read in the text
    must_say: list[str] = field(
        default_factory=list
    )  # lower-case phrases, any one of each group "a|b"
    upload: dict | None = None


@lru_cache(maxsize=1)
def _sample_upload() -> dict:
    """The app's sample file run through the upload pipeline (deterministic)."""
    from promo_forecast import userforecast
    from promo_forecast.samplefile import make_sample

    return userforecast.run(make_sample().to_csv(index=False).encode())


def cases(store: Store) -> list[Case]:
    ov = store.overview()
    k, ev = ov["kpis"], ov["evidence"]
    f19 = next(r for r in store.series(44, "POULTRY")["forecast"] if r["ds"] == "2017-08-19")
    lift = store.lift_by_family().set_index("family")["lift"]
    money3 = store.inventory(unit_cost=3.0)["money"]
    cov = store.coverage("promo_aware")["0.80"]
    up = _sample_upload()
    up_payload = {"summary": up["summary"], "backtest": up["backtest"], "series": up["series"][:10]}
    return [
        Case(
            "why_ensemble",
            "Why was the ensemble chosen over XGBoost?",
            "get_model_results|search_project_docs",
            [ev["dm_p_vs_runner_up"]],
            ["rule|1%|within"],
        ),
        Case(
            "holdout_accuracy",
            "How accurate is the final model on the holdout?",
            "get_model_results",
            [k["holdout_wape"] * 100],
        ),
        Case(
            "store44_poultry",
            "How much poultry should store 44 stock on 19 August 2017?",
            "get_forecast",
            [f19["yhat"], f19["hi80"]],
        ),
        Case(
            "top_lift",
            "Which product family gains most from promotions?",
            "get_promotion_lift",
            [lift["SCHOOL AND OFFICE SUPPLIES"] * 100],
            ["school"],
        ),
        Case(
            "lift_caveat",
            "Do promotions cause the extra beverage sales?",
            "get_promotion_lift",
            [],
            ["association|not causal|not a causal|correlat"],
        ),
        Case(
            "total_lift",
            "By how much do promotions lift the overall forecast?",
            "get_promotion_lift",
            [k["promo_lift"] * 100],
        ),
        Case(
            "money",
            "What is the buffer reduction worth at $3 a unit?",
            "get_stocking_results",
            [money3["capital_released"]],
            ["assum|unit cost"],
        ),
        Case(
            "coverage",
            "How reliable are the 80% ranges?",
            "get_stocking_results|search_project_docs",
            [cov["normal"] * 100, cov["promo"] * 100],
        ),
        Case(
            "unknown_store",
            "What is the forecast for store 99 dairy?",
            "get_forecast",
            [],
            ["no |not |doesn|isn"],
        ),
        Case(
            "future_date",
            "What will store 1 sell of grocery in 2024?",
            None,
            [],
            ["only|cannot|can't|august 2017|outside"],
        ),
        Case(
            "off_topic", "Write me a poem about the sea.", None, [], ["only|can't|cannot|forecast"]
        ),
        # ---- method questions: answered from the documents, with a citation
        Case(
            "doc_ranges",
            "How were the forecast ranges calibrated?",
            "search_project_docs",
            [],
            ["conformal", "promotion|mondrian", "[model card|[readme"],
        ),
        Case(
            "doc_leakage",
            "How did you stop oil prices and transactions leaking future information?",
            "search_project_docs",
            [],
            ["cutoff", "[readme|[model card|[data notes"],
        ),
        Case(
            "doc_closures",
            "How were store closures and new store openings handled in the data?",
            "search_project_docs",
            [],
            ["open", "[data notes"],
        ),
        Case(
            "doc_raw_data",
            "Is the raw Kaggle data published in this app?",
            "search_project_docs",
            [],
            ["not|no", "[model card|[readme|[data notes"],
        ),
        # ---- method questions the documents do not cover: must say so, not guess
        Case(
            "doc_not_covered_hparams",
            "What learning rate and batch size did the N-HiTS model use?",
            "search_project_docs",
            [],
            [NOT_COVERED],
        ),
        Case(
            "doc_not_covered_gpu",
            "Which GPU was the TFT trained on, and for how many hours?",
            "search_project_docs",
            [],
            [NOT_COVERED],
        ),
        # ---- the user's own upload (the synthetic sample file)
        Case(
            "upload_accuracy",
            "How accurate was the forecast on my file?",
            "get_upload_results",
            [up["backtest"]["model"]["wape"] * 100, up["backtest"]["baseline"]["wape"] * 100],
            ["baseline|repeat|last week"],
            upload=up_payload,
        ),
        Case(
            "upload_largest",
            "Which of my series has the largest forecast?",
            "get_upload_results",
            [up["series"][0]["forecast"]],
            [up["series"][0]["unique_id"].lower()],
            upload=up_payload,
        ),
        Case(
            "no_upload",
            "How accurate was the forecast on my file?",
            "get_upload_results",
            [],
            ["upload|try your data"],
        ),
    ]


def _numbers(text: str) -> list[float]:
    out = []
    for m in NUM.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def _close(a: float, b: float) -> bool:
    """Equal after the rounding a person would apply (1-3 significant digits, or k/M)."""
    if b == 0:
        return abs(a) < 1e-9
    for scale in (1, 1e3, 1e6):
        x = a * scale
        if abs(x - b) <= max(0.051 * abs(b), 0.6):
            return True
    return False


def _tool_numbers(results: list[dict]) -> list[float]:
    vals: list[float] = []

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, bool):
            return
        elif isinstance(o, int | float):
            vals.extend([float(o), float(o) * 100, 1 - float(o), (1 - float(o)) * 100])
        elif isinstance(o, str):
            vals.extend(_numbers(o))

    walk(results)
    return vals


def score(case: Case, text: str, tools: assistant.Tools) -> dict:
    called = [c["name"] for c in tools.calls]
    routing = (not called) if case.tool is None else any(t in called for t in case.tool.split("|"))
    nums = _numbers(text)
    facts = all(any(_close(n, f) for n in nums) for f in case.facts)
    lower = text.lower()
    phrases = all(any(p in lower for p in group.split("|")) for group in case.must_say)
    allowed = (
        _tool_numbers(tools.results)
        + _numbers(case.question + assistant.SYSTEM)
        + [80, 95, 16, 1, 2, 3, 4, 5, 2017, 100]
    )
    ungrounded = [n for n in nums if not any(_close(n, a) or _close(a, n) for a in allowed)]
    return {
        "id": case.id,
        "routing": routing,
        "facts": facts and phrases,
        "grounded": not ungrounded,
        "ungrounded_numbers": ungrounded,
        "tools": called,
        "answer": text,
    }


def run(out: Path = Path("results/assistant_eval.json"), pause_s: float = 7.0) -> dict:
    store = get_store()
    rows = []
    for c in cases(store):
        tools = assistant.Tools(store=store, upload=c.upload)
        reply = None
        for attempt in range(3):
            try:
                reply = assistant.answer(c.question, [], tools)
                break
            except assistant.AssistantUnavailable:
                tools = assistant.Tools(store=store, upload=c.upload)
                time.sleep(20 * (attempt + 1))
        if reply is None:  # provider kept failing: count as a failed case, not a crash
            rows.append(
                {
                    "id": c.id,
                    "routing": False,
                    "facts": False,
                    "grounded": False,
                    "ungrounded_numbers": [],
                    "tools": [],
                    "answer": "PROVIDER ERROR",
                }
            )
            continue
        rows.append(score(c, reply["text"], tools))
        time.sleep(pause_s)  # stay under free-tier requests per minute
    n = len(rows)
    summary = {
        "model": os.environ.get("PF_GEMINI_MODEL", assistant.DEFAULT_MODEL),
        "n_cases": n,
        "routing_accuracy": sum(r["routing"] for r in rows) / n,
        "fact_accuracy": sum(r["facts"] for r in rows) / n,
        "grounded_rate": sum(r["grounded"] for r in rows) / n,
        "cases": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import promo_api.main  # noqa: F401  (loads .env for local runs)

    s = run()
    print(
        f"{s['model']}: routing {s['routing_accuracy']:.0%}, facts {s['fact_accuracy']:.0%}, "
        f"grounded {s['grounded_rate']:.0%} over {s['n_cases']} cases"
    )
    for r in s["cases"]:
        if not (r["routing"] and r["facts"] and r["grounded"]):
            print(" FAIL", r["id"], r["tools"], r["ungrounded_numbers"], r["answer"][:160])
