"""Orchestration: chain the Phase 1 loop into one command (Task 13).

`aos run "<idea>"` runs the whole brain end-to-end:

    capture idea note -> index vault -> evaluate idea -> save report
                       -> refresh master index -> update ecosystem state

Each step reuses the module that owns it, so ``run`` is just the glue. It is
designed to work fully offline (hashing embedder + heuristic judge) while
transparently using better backends when they are available.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from . import evaluate as evaluate_mod
from . import indexer as indexer_mod
from . import loader as loader_mod
from . import master_index as master_mod
from . import notes as notes_mod
from . import state as state_mod

PathLike = Union[str, Path]


@dataclass
class RunResult:
    """Summary of an `aos run` invocation."""

    idea: str
    idea_note_path: Optional[str] = None
    idea_note_created: bool = False
    report_path: Optional[str] = None
    master_path: Optional[str] = None
    candidate_count: int = 0
    judge: str = "heuristic"
    index_stats: dict = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "idea": self.idea,
            "idea_note_path": self.idea_note_path,
            "idea_note_created": self.idea_note_created,
            "report_path": self.report_path,
            "master_path": self.master_path,
            "candidate_count": self.candidate_count,
            "judge": self.judge,
            "index_stats": self.index_stats,
            "steps": self.steps,
        }


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _ensure_idea_note(root: Path, idea: str) -> tuple[Optional[Path], bool]:
    """Create an idea note for ``idea`` unless one with that title exists."""
    for obj in loader_mod.load_ideas(root):
        if obj.title.strip().lower() == idea.strip().lower():
            return obj.source_path, False
    note = notes_mod.new_note(
        "idea",
        idea,
        body=f"## One-liner\n\n{idea}\n\n## Notes\n",
        status="raw",
        tags=["captured"],
    )
    path = notes_mod.write_note(note, root)
    return path, True


def run_idea(
    root: PathLike,
    idea: str,
    embedder: Any,
    store: Any,
    *,
    router: Any = None,
    k: int = 5,
    capture_idea: bool = True,
    save_report: bool = True,
) -> RunResult:
    """Run the full idea -> intel loop and update the ecosystem state."""
    root = Path(root).expanduser().resolve()
    result = RunResult(idea=idea)

    # 1. Capture the idea as a note.
    if capture_idea:
        idea_path, created = _ensure_idea_note(root, idea)
        if idea_path is not None:
            result.idea_note_path = _rel(idea_path, root)
            result.idea_note_created = created
            result.steps.append(
                f"{'created' if created else 'found'} idea note"
            )

    # 2. Index the vault (incremental).
    stats = indexer_mod.index_workspace(root, embedder, store)
    result.index_stats = stats.as_dict()
    result.steps.append(
        f"indexed ({stats.notes_indexed} new, {stats.total_chunks} chunks)"
    )

    # 3. Evaluate the idea against the vault.
    report = evaluate_mod.evaluate_idea(idea, embedder, store, k=k, router=router)
    result.candidate_count = len(report.items)
    result.judge = report.judge
    result.steps.append(f"evaluated ({len(report.items)} candidates)")

    # 4. Save the evaluation report.
    if save_report and report.items:
        note = evaluate_mod.build_report_note(report, root)
        report_path = notes_mod.write_note(note, root)
        result.report_path = _rel(report_path, root)
        result.steps.append("saved report")

    # 5. Refresh the master index.
    _index, master_path = master_mod.refresh_master_index(root)
    result.master_path = _rel(master_path, root)
    result.steps.append("refreshed master index")

    # 6. Update the ecosystem state.
    state = state_mod.load_state(root)
    state_mod.record_run(
        state,
        {
            "idea": idea,
            "report_path": result.report_path,
            "candidates": result.candidate_count,
            "judge": result.judge,
        },
    )
    state_mod.update_stats(
        state,
        {
            "notes": stats.notes_seen,
            "index_chunks": stats.total_chunks,
            "by_type": _count_by_type(root),
        },
    )
    state_mod.save_state(root, state)
    result.steps.append("updated ecosystem state")

    return result


def _count_by_type(root: Path) -> dict:
    counts: dict[str, int] = {}
    for obj in loader_mod.load_notes(root):
        counts[obj.type] = counts.get(obj.type, 0) + 1
    return counts
