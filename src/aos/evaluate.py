"""Idea-to-intel evaluation engine (Phase 1, Task 11).

`aos evaluate "<idea>"` answers: *given everything in my vault, what helps this
idea and why?* The pipeline is:

1. **Similarity** -- embed the idea and retrieve the most similar note chunks
   from the vector index, grouped to the best chunk per note.
2. **Judgment** -- score each candidate's relevance and explain *why* it helps.
   The default judge is a dependency-free keyword-overlap heuristic; when a
   router is supplied, the heavy model (12B) is asked for a score + reason,
   falling back to the heuristic on any error.
3. **Rank** -- combine similarity and judgment into one score and order the
   candidates into a "what helps + why" report that can be saved as a note.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from . import indexer as indexer_mod
from . import loader as loader_mod
from . import notes as notes_mod

PathLike = Union[str, Path]

#: Weights for the combined score.
_SIM_WEIGHT = 0.6
_JUDGE_WEIGHT = 0.4


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


@dataclass
class Candidate:
    """A vault note surfaced as potentially relevant to an idea."""

    note_title: str
    note_path: str
    note_type: str
    similarity: float
    snippet: str


@dataclass
class Judgment:
    """A relevance judgment for a candidate: a 0-10 score and a reason."""

    relevance: float
    why: str
    model: str = "heuristic"


@dataclass
class EvalItem:
    """A ranked evaluation item: candidate + judgment + combined score."""

    candidate: Candidate
    judgment: Judgment

    @property
    def combined(self) -> float:
        sim01 = max(0.0, min(1.0, self.candidate.similarity))
        judge01 = max(0.0, min(1.0, self.judgment.relevance / 10.0))
        return round(_SIM_WEIGHT * sim01 + _JUDGE_WEIGHT * judge01, 4)

    def to_dict(self, root: Optional[PathLike] = None) -> dict:
        path = self.candidate.note_path
        if root is not None:
            try:
                path = str(Path(path).relative_to(Path(root)))
            except ValueError:
                pass
        return {
            "title": self.candidate.note_title,
            "type": self.candidate.note_type,
            "path": path,
            "similarity": round(self.candidate.similarity, 4),
            "relevance": round(self.judgment.relevance, 2),
            "combined": self.combined,
            "why": self.judgment.why,
            "judge": self.judgment.model,
            "snippet": self.candidate.snippet,
        }


@dataclass
class EvalReport:
    """The ranked outcome of evaluating an idea against the vault."""

    idea: str
    items: list[EvalItem] = field(default_factory=list)
    judge: str = "heuristic"

    def to_dict(self, root: Optional[PathLike] = None) -> dict:
        return {
            "idea": self.idea,
            "judge": self.judge,
            "count": len(self.items),
            "items": [it.to_dict(root) for it in self.items],
        }

    def to_markdown(self, root: Optional[PathLike] = None) -> str:
        lines = [
            f"**Idea:** {self.idea}",
            "",
            f"Judged with: `{self.judge}`. Ranked by combined similarity + "
            "relevance score.",
            "",
            "## What helps this idea (ranked)",
            "",
        ]
        if not self.items:
            lines.append("_No related material found in the vault yet._")
            return "\n".join(lines)

        for rank, item in enumerate(self.items, start=1):
            d = item.to_dict(root)
            lines.append(
                f"{rank}. **{d['title']}** "
                f"(score {d['combined']:.2f}; sim {d['similarity']:.2f}, "
                f"relevance {d['relevance']:.0f}/10)"
            )
            lines.append(f"   - why: {d['why']}")
            lines.append(f"   - source: `{d['path']}` ({d['type']})")
            lines.append("")
        return "\n".join(lines).strip()


Judge = Callable[[str, Candidate], Judgment]


# --------------------------------------------------------------------------- #
# Candidate gathering
# --------------------------------------------------------------------------- #


def gather_candidates(
    idea: str,
    embedder: Any,
    store: Any,
    *,
    k: int = 5,
    pool_multiplier: int = 4,
) -> list[Candidate]:
    """Retrieve the top-``k`` distinct notes most similar to ``idea``.

    Searches a larger chunk pool, then keeps the best-scoring chunk per note.
    """
    result = indexer_mod.semantic_search(
        idea, embedder, store, k=max(k * pool_multiplier, k)
    )
    best: dict[str, Candidate] = {}
    for hit in result.hits:
        rec = hit.record
        existing = best.get(rec.note_path)
        if existing is None or hit.score > existing.similarity:
            best[rec.note_path] = Candidate(
                note_title=rec.note_title or Path(rec.note_path).stem,
                note_path=rec.note_path,
                note_type=rec.note_type,
                similarity=hit.score,
                snippet=rec.text.strip().replace("\n", " ")[:280],
            )
    ranked = sorted(best.values(), key=lambda c: c.similarity, reverse=True)
    return ranked[:k]


# --------------------------------------------------------------------------- #
# Judges
# --------------------------------------------------------------------------- #


def heuristic_judge(idea: str, candidate: Candidate) -> Judgment:
    """Score relevance by keyword overlap between the idea and the candidate."""
    idea_kw = set(loader_mod.extract_keywords(idea, top_k=15))
    cand_kw = set(
        loader_mod.extract_keywords(
            f"{candidate.note_title}\n{candidate.snippet}", top_k=15
        )
    )
    overlap = sorted(idea_kw & cand_kw)

    # Blend keyword overlap with the embedding similarity for a 0-10 score.
    overlap_score = min(len(overlap) / 5.0, 1.0)
    sim01 = max(0.0, min(1.0, candidate.similarity))
    relevance = round(10.0 * (0.5 * overlap_score + 0.5 * sim01), 1)

    if overlap:
        why = "Shares key concepts: " + ", ".join(overlap[:5])
    elif sim01 > 0:
        why = "Semantically related content (no exact keyword overlap)"
    else:
        why = "Weak connection to the idea"
    return Judgment(relevance=relevance, why=why, model="heuristic")


def make_llm_judge(router: Any) -> Judge:
    """Build a judge that asks the heavy model to score + explain relevance.

    Any failure (no backend, malformed reply) falls back to the heuristic judge,
    so evaluation always produces a result.
    """
    try:
        router.set_head("heavy")
    except Exception:
        pass

    def _judge(idea: str, candidate: Candidate) -> Judgment:
        prompt = (
            "You assess whether a note helps develop an idea.\n\n"
            f"IDEA: {idea}\n\n"
            f"NOTE TITLE: {candidate.note_title}\n"
            f"NOTE EXCERPT: {candidate.snippet}\n\n"
            "Reply on ONE line exactly as:\n"
            "SCORE: <0-10> | WHY: <one concise sentence>"
        )
        try:
            result = router.chat(prompt)
            content = loader_mod._extract_text(result.response)
            parsed = _parse_judgment(content)
            if parsed is not None:
                score, why = parsed
                model = getattr(result, "model_id", "heavy")
                return Judgment(relevance=score, why=why, model=model)
        except Exception:
            pass
        return heuristic_judge(idea, candidate)

    return _judge


_SCORE_RE = re.compile(r"SCORE:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_WHY_RE = re.compile(r"WHY:\s*(.+)", re.IGNORECASE | re.DOTALL)


def _parse_judgment(text: str) -> Optional[tuple[float, str]]:
    if not text:
        return None
    score_m = _SCORE_RE.search(text)
    why_m = _WHY_RE.search(text)
    if not score_m:
        return None
    score = max(0.0, min(10.0, float(score_m.group(1))))
    why = why_m.group(1).strip().splitlines()[0].strip() if why_m else "(no reason given)"
    return score, why


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def evaluate_idea(
    idea: str,
    embedder: Any,
    store: Any,
    *,
    k: int = 5,
    judge: Optional[Judge] = None,
    router: Any = None,
) -> EvalReport:
    """Evaluate ``idea`` against the indexed vault and rank what helps it.

    Judge selection: an explicit ``judge`` wins; else if ``router`` is given the
    LLM judge is used (heuristic fallback per candidate); else the heuristic.
    """
    if judge is None:
        judge = make_llm_judge(router) if router is not None else heuristic_judge

    candidates = gather_candidates(idea, embedder, store, k=k)
    items = [EvalItem(c, judge(idea, c)) for c in candidates]
    items.sort(key=lambda it: it.combined, reverse=True)

    judge_name = items[0].judgment.model if items else "heuristic"
    return EvalReport(idea=idea, items=items, judge=judge_name)


def build_report_note(report: EvalReport, root: PathLike) -> notes_mod.Note:
    """Build an ``intel-report`` note summarizing an evaluation."""
    return notes_mod.new_note(
        "intel-report",
        f"Evaluation: {report.idea}",
        body=report.to_markdown(root),
        tags=["evaluation"],
        source=f"aos-evaluate:{report.idea}",
    )
