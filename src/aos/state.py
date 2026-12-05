"""Ecosystem state sync (Phase 1, Task 13).

A single JSON file, ``.aos/ecosystem_state.json``, records the moving parts of
the workspace: registered on-demand agents, a rolling log of orchestration
runs, and the latest vault/index statistics. It is the shared source of truth
that ``aos run`` and ``aos new-agent`` read and update.

The functions here are pure dict transforms plus load/save, so they are easy to
test and never depend on the rest of the system.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Union

PathLike = Union[str, Path]

STATE_DIR = ".aos"
STATE_FILE = f"{STATE_DIR}/ecosystem_state.json"
STATE_VERSION = 1
MAX_RUNS = 20


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def state_path(root: PathLike) -> Path:
    return Path(root) / STATE_FILE


def default_state() -> dict:
    return {
        "state_version": STATE_VERSION,
        "updated_at": _now(),
        "agents": [],
        "runs": [],
        "stats": {},
    }


def load_state(root: PathLike) -> dict:
    """Load the ecosystem state, returning a fresh default if absent/corrupt."""
    path = state_path(root)
    if not path.is_file():
        return default_state()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default_state()
    if not isinstance(data, dict):
        return default_state()
    # Preserve all persisted keys (e.g. active_persona), backfilling the
    # required collections so callers can rely on them.
    base = default_state()
    base.update(data)
    for key in ("agents", "runs", "stats"):
        base.setdefault(key, default_state()[key])
    return base


def save_state(root: PathLike, state: dict) -> Path:
    """Persist ``state`` (stamping ``updated_at``) and return the file path."""
    state["updated_at"] = _now()
    path = state_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Mutations (pure dict transforms)
# --------------------------------------------------------------------------- #


def register_agent(state: dict, agent: dict) -> dict:
    """Add or update an agent (keyed by ``name``) in ``state``."""
    agents = state.setdefault("agents", [])
    name = agent.get("name")
    for i, existing in enumerate(agents):
        if existing.get("name") == name:
            merged = {**existing, **agent, "updated_at": _now()}
            agents[i] = merged
            return state
    agent = {**agent, "registered_at": _now()}
    agents.append(agent)
    return state


def find_agent(state: dict, name: str) -> Any:
    for agent in state.get("agents", []):
        if agent.get("name") == name:
            return agent
    return None


def record_run(state: dict, run: dict, *, keep: int = MAX_RUNS) -> dict:
    """Prepend a run summary (newest first), keeping at most ``keep``."""
    runs = state.setdefault("runs", [])
    runs.insert(0, {**run, "at": _now()})
    del runs[keep:]
    return state


def update_stats(state: dict, stats: dict) -> dict:
    state["stats"] = dict(stats)
    return state
