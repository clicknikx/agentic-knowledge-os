"""Master index + notification callouts (Phase 1, Task 12).

`aos master` regenerates ``VAULT-MASTER-INDEX.md`` -- a single map-of-content
note that gives a bird's-eye view of the vault:

* a **Notifications** callout (the "notification module"): counts and the most
  recently added notes,
* **Integration proposals**: heuristic suggestions for links to make and next
  commands to run (e.g. connect an idea to a related source, re-index), and
* per-type sections (Ideas, Reports, Sources, Transcripts, Projects) with
  Obsidian wikilinks.

Everything is derived deterministically from the loaded notes, so a refresh is
idempotent for an unchanged vault.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from . import loader as loader_mod
from . import notes as notes_mod

PathLike = Union[str, Path]

MASTER_FILENAME = "VAULT-MASTER-INDEX"
MASTER_TITLE = "Vault Master Index"

#: Type -> (section heading, order) for the per-type listings.
_SECTIONS = [
    ("idea", "Ideas"),
    ("intel-report", "Reports"),
    ("source", "Sources"),
    ("transcript", "Transcripts"),
    ("project", "Projects"),
]


@dataclass
class MasterIndex:
    """The computed contents of the master index."""

    counts: dict[str, int] = field(default_factory=dict)
    total: int = 0
    notifications: list[str] = field(default_factory=list)
    proposals: list[str] = field(default_factory=list)
    body: str = ""

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "counts": self.counts,
            "notifications": self.notifications,
            "proposals": self.proposals,
        }


def _wikilink(obj: loader_mod.ContextObject) -> str:
    stem = Path(obj.source_path).stem
    title = obj.title or stem
    return f"[[{stem}|{title}]]"


def _date_only(created: str) -> str:
    return created.split("T", 1)[0] if created else "?"


def _build_proposals(
    objects: list[loader_mod.ContextObject],
) -> list[str]:
    """Heuristic integration proposals derived from the loaded notes."""
    proposals: list[str] = []

    ideas = [o for o in objects if o.type == "idea"]
    supporting = [o for o in objects if o.type in ("source", "transcript", "intel-report")]

    # Propose links between ideas and supporting material by keyword overlap.
    for idea in ideas:
        idea_kw = set(idea.keywords)
        best: Optional[loader_mod.ContextObject] = None
        best_overlap: list[str] = []
        for cand in supporting:
            overlap = sorted(idea_kw & set(cand.keywords))
            if len(overlap) > len(best_overlap):
                best, best_overlap = cand, overlap
        if best is not None and best_overlap:
            proposals.append(
                f"Link {_wikilink(idea)} with {_wikilink(best)} "
                f"(shared: {', '.join(best_overlap[:4])})"
            )

    # Workflow proposals referencing other modules.
    if ideas:
        proposals.append(
            f"Run `aos index` then `aos evaluate` on your {len(ideas)} idea(s) "
            "to score them against the vault."
        )
    unlinked_sources = [o for o in supporting if o.type == "source"]
    if unlinked_sources:
        proposals.append(
            f"{len(unlinked_sources)} ingested source(s) available - consider "
            "`aos ask` to surface them for an idea."
        )
    return proposals[:8]


def build_master_index(
    root: PathLike,
    *,
    recent: int = 5,
    load: Callable[..., list[loader_mod.ContextObject]] = loader_mod.load_notes,
) -> MasterIndex:
    """Compute the master index contents by scanning the vault."""
    objects = [
        o for o in load(root) if o.type != "master-index"
    ]

    counts: dict[str, int] = {}
    for o in objects:
        counts[o.type] = counts.get(o.type, 0) + 1

    # Notifications: newest notes across all types.
    by_recent = sorted(objects, key=lambda o: o.created, reverse=True)
    notifications = [
        f"{_wikilink(o)} - {o.type} - {_date_only(o.created)}"
        for o in by_recent[:recent]
    ]

    proposals = _build_proposals(objects)

    body = _render_body(objects, counts, len(objects), notifications, proposals)

    return MasterIndex(
        counts=counts,
        total=len(objects),
        notifications=notifications,
        proposals=proposals,
        body=body,
    )


def _render_body(
    objects: list[loader_mod.ContextObject],
    counts: dict[str, int],
    total: int,
    notifications: list[str],
    proposals: list[str],
) -> str:
    lines: list[str] = []

    # -- Notifications callout (the notification module) ------------------- #
    breakdown = ", ".join(
        f"{counts[t]} {label.lower()}" for t, label in _SECTIONS if counts.get(t)
    )
    lines.append("> [!info] Notifications")
    lines.append(f"> {total} notes in the vault" + (f" ({breakdown})." if breakdown else "."))
    if notifications:
        lines.append("> ")
        lines.append("> Recently added:")
        for item in notifications:
            lines.append(f"> - {item}")
    lines.append("")

    # -- Integration proposals callout ------------------------------------ #
    lines.append("> [!tip] Integration proposals")
    if proposals:
        for p in proposals:
            lines.append(f"> - {p}")
    else:
        lines.append("> - Nothing to propose yet - capture an idea to get started.")
    lines.append("")

    # -- Per-type sections ------------------------------------------------- #
    by_type: dict[str, list[loader_mod.ContextObject]] = {}
    for o in objects:
        by_type.setdefault(o.type, []).append(o)

    for note_type, heading in _SECTIONS:
        items = by_type.get(note_type)
        if not items:
            continue
        lines.append(f"## {heading}")
        lines.append("")
        for o in sorted(items, key=lambda x: x.title.lower()):
            suffix = f" - _{o.status}_" if o.status else ""
            lines.append(f"- {_wikilink(o)}{suffix}")
        lines.append("")

    return "\n".join(lines).strip()


def refresh_master_index(
    root: PathLike,
    *,
    recent: int = 5,
    load: Callable[..., list[loader_mod.ContextObject]] = loader_mod.load_notes,
) -> tuple[MasterIndex, Path]:
    """Rebuild ``VAULT-MASTER-INDEX.md`` and write it into the vault."""
    index = build_master_index(root, recent=recent, load=load)
    note = notes_mod.new_note(
        "master-index",
        MASTER_TITLE,
        body=index.body,
        tags=["index", "moc"],
    )
    path = notes_mod.write_note(
        note, root, filename=MASTER_FILENAME, overwrite=True
    )
    return index, path
