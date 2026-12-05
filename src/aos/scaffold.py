"""Workspace scaffolding for the Agentic Knowledge OS.

This module is the single source of truth for the on-disk layout of a
workspace: an Obsidian vault using a PARA + Agent structure plus the runtime
data directories used by later phases (vector store, model files, ingestion
staging, logs, config).

The logic here is intentionally pure and dependency-free so it can be unit
tested without installing the package or any heavy dependencies. The CLI in
``aos.cli`` is a thin wrapper around :func:`init_workspace`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Union

from . import __version__

PathLike = Union[str, Path]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

WORKSPACE_NAME = "Agentic Knowledge OS"
WORKSPACE_VERSION = __version__
#: Bump when the directory layout changes in a backwards-incompatible way.
STRUCTURE_VERSION = 1

MARKER_DIR = ".aos"
MARKER_FILE = f"{MARKER_DIR}/workspace.json"

VAULT_DIR = "vault"
DATA_DIR = "data"
CONFIG_DIR = "config"
LOGS_DIR = "logs"

AGENT_DIR = f"{VAULT_DIR}/05-Agent"

#: The four assistant personas. JARVIS is the default orchestrator.
PERSONAS: tuple[str, ...] = ("JARVIS", "FRIDAY", "EDITH", "KAREN")

# --------------------------------------------------------------------------- #
# Directory manifest
# --------------------------------------------------------------------------- #

_TOP_DIRS: list[str] = [
    MARKER_DIR,
    CONFIG_DIR,
    LOGS_DIR,
]

_VAULT_DIRS: list[str] = [
    VAULT_DIR,
    f"{VAULT_DIR}/00-Inbox",
    f"{VAULT_DIR}/01-Projects",
    f"{VAULT_DIR}/02-Areas",
    f"{VAULT_DIR}/03-Resources",
    f"{VAULT_DIR}/04-Archive",
    AGENT_DIR,
    f"{AGENT_DIR}/Reports",
    f"{AGENT_DIR}/Ideas",
    f"{AGENT_DIR}/Index",
    f"{AGENT_DIR}/Sources",
    f"{AGENT_DIR}/Prompts",
    f"{AGENT_DIR}/Memory",
    f"{AGENT_DIR}/Logs",
    f"{AGENT_DIR}/Personas",
    *[f"{AGENT_DIR}/Personas/{name}" for name in PERSONAS],
    f"{VAULT_DIR}/_attachments",
    f"{VAULT_DIR}/_templates",
    f"{VAULT_DIR}/.obsidian",
]

_DATA_DIRS: list[str] = [
    DATA_DIR,
    f"{DATA_DIR}/lancedb",
    f"{DATA_DIR}/models",
    f"{DATA_DIR}/models/gguf",
    f"{DATA_DIR}/ingest",
    f"{DATA_DIR}/ingest/raw",
    f"{DATA_DIR}/ingest/processed",
    f"{DATA_DIR}/audio",
    f"{DATA_DIR}/cache",
]

#: Every directory (relative to the workspace root) that ``init`` creates.
DIRECTORIES: list[str] = [*_TOP_DIRS, *_VAULT_DIRS, *_DATA_DIRS]


# --------------------------------------------------------------------------- #
# Seed file content
# --------------------------------------------------------------------------- #

_VAULT_README = """\
# Vault

This is an [Obsidian](https://obsidian.md) vault using a **PARA + Agent**
layout. It is the knowledge store for the Agentic Knowledge OS.

- **00-Inbox** - fast capture; triage from here.
- **01-Projects** - things with a goal and a deadline.
- **02-Areas** - ongoing responsibilities to maintain.
- **03-Resources** - reference material and topics of interest.
- **04-Archive** - inactive items from the above.
- **05-Agent** - the agent's working area (reports, ideas, personas, memory).

Folders prefixed with `_` (`_attachments`, `_templates`) and `.obsidian`
are infrastructure, not knowledge categories.
"""

_MASTER_INDEX = """\
---
type: master-index
tags: [index, moc]
---

# Master Index

The agent links new intel reports, extracted ideas, and notable sources here.

> [!info] Notifications
> New items appear in the sections below as they are created.

## Reports

## Ideas

## Recent Sources
"""

_REPORT_TEMPLATE = """\
---
type: intel-report
created: {{date}}
source:
tags: [report]
---

# {{title}}

## Summary

## Key findings

## Details

## Sources
"""

_IDEA_TEMPLATE = """\
---
type: idea
created: {{date}}
status: raw
tags: [idea]
---

# {{title}}

## One-liner

## Why it matters

## Open questions

## Next steps
"""

#: Short profiles used to seed each persona note.
PERSONA_PROFILES: dict[str, dict[str, str]] = {
    "JARVIS": {
        "role": "Primary orchestrator",
        "tone": "calm, precise, proactive",
        "default": "true",
        "summary": (
            "Default persona. Coordinates tasks, routes work to the other "
            "personas, and keeps a steady, anticipatory tone."
        ),
    },
    "FRIDAY": {
        "role": "Fast executor",
        "tone": "efficient, witty, action-first",
        "default": "false",
        "summary": (
            "Handles rapid execution and automation. Gets to the point and "
            "moves quickly through well-defined tasks."
        ),
    },
    "EDITH": {
        "role": "Intelligence analyst",
        "tone": "thorough, analytical, neutral",
        "default": "false",
        "summary": (
            "Turns raw ideas and ingested sources into structured intel "
            "reports. Favours evidence, structure, and citations."
        ),
    },
    "KAREN": {
        "role": "Critical reviewer",
        "tone": "blunt, skeptical, constructive",
        "default": "false",
        "summary": (
            "Red-teams ideas and drafts. Surfaces risks, gaps, and "
            "counterarguments before they become problems."
        ),
    },
}


def _persona_note(name: str) -> str:
    profile = PERSONA_PROFILES[name]
    return (
        "---\n"
        f"persona: {name}\n"
        f"role: {profile['role']}\n"
        f"tone: {profile['tone']}\n"
        f"default: {profile['default']}\n"
        "tags: [persona]\n"
        "---\n\n"
        f"# {name}\n\n"
        f"**Role:** {profile['role']}  \n"
        f"**Tone:** {profile['tone']}\n\n"
        f"{profile['summary']}\n\n"
        "## System prompt\n\n"
        "_Define this persona's system prompt here._\n\n"
        "## Notes\n"
    )


def static_seed_files() -> dict[str, str]:
    """Return a mapping of ``relative path -> file content`` for seed files.

    These are the meaningful starter files (vault docs, templates, persona
    notes, minimal Obsidian config). The dynamic workspace marker is written
    separately by :func:`init_workspace`.
    """
    files: dict[str, str] = {
        f"{VAULT_DIR}/README.md": _VAULT_README,
        f"{VAULT_DIR}/.obsidian/app.json": "{}\n",
        f"{AGENT_DIR}/Index/Master Index.md": _MASTER_INDEX,
        f"{VAULT_DIR}/_templates/Report.md": _REPORT_TEMPLATE,
        f"{VAULT_DIR}/_templates/Idea.md": _IDEA_TEMPLATE,
    }
    for name in PERSONAS:
        files[f"{AGENT_DIR}/Personas/{name}/{name}.md"] = _persona_note(name)
    return files


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _leaf_dirs(dirs: list[str]) -> list[str]:
    """Directories in ``dirs`` that have no sub-directory also in ``dirs``."""
    leaves: list[str] = []
    for d in dirs:
        prefix = d + "/"
        if not any(other.startswith(prefix) for other in dirs):
            leaves.append(d)
    return leaves


def expected_paths() -> list[str]:
    """All relative paths (dirs + seed files + marker) a workspace must have."""
    paths: list[str] = list(DIRECTORIES)
    paths.extend(static_seed_files().keys())
    paths.append(MARKER_FILE)
    return paths


def is_initialized(root: PathLike) -> bool:
    """True if ``root`` already contains a workspace marker file."""
    return (Path(root) / MARKER_FILE).is_file()


def missing_paths(root: PathLike) -> list[str]:
    """Return the expected paths that are absent under ``root``."""
    base = Path(root)
    return [rel for rel in expected_paths() if not (base / rel).exists()]


def _build_manifest(root: Path) -> dict:
    """Build the workspace marker payload, preserving ``created_at`` if present."""
    created_at = datetime.now(timezone.utc).isoformat()
    marker = root / MARKER_FILE
    if marker.is_file():
        try:
            existing = json.loads(marker.read_text(encoding="utf-8"))
            created_at = existing.get("created_at", created_at)
        except (json.JSONDecodeError, OSError):
            pass
    return {
        "name": WORKSPACE_NAME,
        "workspace_version": WORKSPACE_VERSION,
        "structure_version": STRUCTURE_VERSION,
        "created_at": created_at,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "paths": {
            "vault": VAULT_DIR,
            "data": DATA_DIR,
            "config": CONFIG_DIR,
            "logs": LOGS_DIR,
        },
        "personas": list(PERSONAS),
    }


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


@dataclass
class InitResult:
    """Summary of an :func:`init_workspace` run."""

    root: Path
    existed: bool = False
    created_dirs: list[str] = field(default_factory=list)
    created_files: list[str] = field(default_factory=list)

    @property
    def created_anything(self) -> bool:
        return bool(self.created_dirs or self.created_files)


def init_workspace(root: PathLike, *, force: bool = False) -> InitResult:
    """Create (or repair) a workspace at ``root``.

    Idempotent: existing directories and seed files are left untouched unless
    ``force`` is set, in which case seed files and the marker are rewritten.
    Empty leaf directories receive a ``.gitkeep`` so they survive version
    control.
    """
    base = Path(root).expanduser().resolve()
    result = InitResult(root=base, existed=is_initialized(base))

    base.mkdir(parents=True, exist_ok=True)

    # 1. Directories.
    for rel in DIRECTORIES:
        target = base / rel
        if not target.exists():
            target.mkdir(parents=True, exist_ok=True)
            result.created_dirs.append(rel)

    # 2. Static seed files.
    for rel, content in static_seed_files().items():
        target = base / rel
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            result.created_files.append(rel)
        elif force:
            target.write_text(content, encoding="utf-8")

    # 3. Workspace marker.
    marker = base / MARKER_FILE
    marker_existed = marker.is_file()
    if not marker_existed:
        result.created_files.append(MARKER_FILE)
    if not marker_existed or force:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps(_build_manifest(base), indent=2) + "\n", encoding="utf-8"
        )

    # 4. Keep empty leaf directories under version control.
    for rel in _leaf_dirs(DIRECTORIES):
        target = base / rel
        if target.is_dir() and not any(target.iterdir()):
            gitkeep = target / ".gitkeep"
            gitkeep.write_text("", encoding="utf-8")
            result.created_files.append(f"{rel}/.gitkeep")

    return result
