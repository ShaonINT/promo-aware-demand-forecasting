"""Retrieval over the project's written documents, for method questions.

The corpus is small (README, model card, data notes), so retrieval is BM25 over
heading-delimited sections: no embedding model, no extra memory, deterministic
and testable. Each passage carries a citation label ("Model card > Uncertainty
and stocking"). Passages that score low, or match too little of the question,
are dropped, so a question the documents do not cover returns nothing and the
assistant says so instead of guessing.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DOCS = {
    "README.md": "README",
    "docs/model_card.md": "Model card",
    "docs/data_notes.md": "Data notes",
}
MAX_CHARS = 900  # long sections are split on paragraphs to about this size
MIN_SCORE = 1.5  # BM25 floor
MIN_COVERAGE = 0.5  # share of the query's IDF weight a passage must match
K1, B = 1.5, 0.75

STOP = set(
    """a an and are as at be by can do does for from has have how i in is it its of on or
    that the their this to was were what when where which who why will with you your about
    did into than then there these they those use used using me my our we handle handled
    handling deal dealt treat treated done work explain approach tell information
    stop prevent avoid""".split()
)
# Words people use for things the documents name differently.
SYNONYMS = {
    "predict": "forecast",
    "prediction": "forecast",
    "interval": "range",
    "intervals": "ranges",
    "uncertainty": "range",
    "chose": "chosen",
    "pick": "chosen",
    "picked": "chosen",
    "select": "chosen",
    "selected": "chosen",
    "leak": "leakage",
    "leaks": "leakage",
    "leaking": "leakage",
    "leaked": "leakage",
}
TOKEN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")


def _stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def tokens(text: str) -> list[str]:
    words = (SYNONYMS.get(t, t) for t in TOKEN.findall(text.lower()))
    return [_stem(t) for t in words if t not in STOP]


@dataclass(frozen=True)
class Passage:
    source: str  # citation label
    text: str


def _split(doc_label: str, md: str) -> list[Passage]:
    out: list[Passage] = []
    title, buf = "", []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if not body:
            return
        label = f"{doc_label} > {title}" if title else doc_label
        chunk = ""
        for para in re.split(r"\n\s*\n", body):
            if chunk and len(chunk) + len(para) > MAX_CHARS:
                out.append(Passage(label, chunk.strip()))
                chunk = ""
            chunk += para + "\n\n"
        if chunk.strip():
            out.append(Passage(label, chunk.strip()))

    for line in md.splitlines():
        m = re.match(r"^(#{1,3})\s+(.*)", line)
        if m:
            flush()
            title, buf = m.group(2).strip(), []
        else:
            buf.append(line)
    flush()
    return out


def docs_dir() -> Path:
    env = os.environ.get("PF_DOCS_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[2]


class Index:
    def __init__(self, passages: list[Passage]):
        self.passages = passages
        # Section titles count twice: they say what a passage is about.
        self.docs = [Counter(tokens(f"{p.source} {p.source} {p.text}")) for p in passages]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(t for d in self.docs for t in d)
        n = len(passages)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 3) -> list[tuple[float, Passage]]:
        q = set(tokens(query))
        weight = sum(self.idf.get(t, max(self.idf.values(), default=1.0)) for t in q) or 1.0
        scored = []
        for p, d, n in zip(self.passages, self.docs, self.lens, strict=True):
            s = sum(
                self.idf[t] * d[t] * (K1 + 1) / (d[t] + K1 * (1 - B + B * n / self.avg))
                for t in q
                if t in d
            )
            covered = sum(self.idf[t] for t in q if t in d) / weight
            if s >= MIN_SCORE and covered >= MIN_COVERAGE:
                scored.append((s, p))
        return sorted(scored, key=lambda x: -x[0])[:k]


@lru_cache(maxsize=1)
def get_index() -> Index:
    root = docs_dir()
    passages: list[Passage] = []
    for rel, label in DOCS.items():
        path = root / rel
        if path.exists():
            passages += _split(label, path.read_text(encoding="utf-8"))
    if not passages:
        raise FileNotFoundError(f"No project documents found under {root}")
    return Index(passages)
