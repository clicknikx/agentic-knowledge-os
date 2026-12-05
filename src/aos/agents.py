"""On-demand agent scaffolding + registration (Phase 1, Task 13).

`aos new-agent <name>` does two things:

1. writes an ``agent`` note into the vault (``05-Agent/Agents/``) describing the
   agent's role, model, and colour, and
2. registers the agent in ``.aos/ecosystem_state.json`` so it is discoverable.

Because the agent is a normal vault note, re-indexing makes it show up in
semantic search (`aos ask`) too -- that is how a freshly scaffolded agent
"appears in search".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from . import notes as notes_mod
from . import state as state_mod

PathLike = Union[str, Path]

DEFAULT_ROLE = "assistant"


@dataclass
class AgentSpec:
    name: str
    role: str = DEFAULT_ROLE
    description: str = ""
    model: str = ""
    color: str = ""


def _agent_body(spec: AgentSpec) -> str:
    lines = ["## Role", "", spec.role, "", "## Description", ""]
    lines.append(spec.description or "_No description provided._")
    lines.append("")
    lines.append("## Configuration")
    lines.append("")
    lines.append(f"- model: {spec.model or '(default head)'}")
    lines.append(f"- color: {spec.color or '(unset)'}")
    lines.append("")
    lines.append("## System prompt")
    lines.append("")
    lines.append("_Define this agent's system prompt here._")
    return "\n".join(lines)


def build_agent_note(spec: AgentSpec) -> notes_mod.Note:
    """Build a schema-valid ``agent`` note from a spec."""
    extra: dict = {"role": spec.role}
    if spec.model:
        extra["model"] = spec.model
    if spec.color:
        extra["color"] = spec.color
    return notes_mod.new_note(
        "agent",
        spec.name,
        body=_agent_body(spec),
        tags=["agent"],
        **extra,
    )


def new_agent(
    root: PathLike,
    name: str,
    *,
    role: str = DEFAULT_ROLE,
    description: str = "",
    model: str = "",
    color: str = "",
    overwrite: bool = False,
) -> tuple[notes_mod.Note, Path, dict]:
    """Scaffold an agent note and register it in the ecosystem state.

    Returns ``(note, note_path, state)``.
    """
    spec = AgentSpec(
        name=name, role=role, description=description, model=model, color=color
    )
    note = build_agent_note(spec)

    filename = notes_mod.slugify(name)
    path = notes_mod.write_note(note, root, filename=filename, overwrite=overwrite)

    rel = str(path)
    try:
        rel = str(path.relative_to(Path(root)))
    except ValueError:
        pass

    state = state_mod.load_state(root)
    state_mod.register_agent(
        state,
        {
            "name": name,
            "role": role,
            "description": description,
            "model": model,
            "color": color,
            "note_path": rel,
        },
    )
    state_mod.save_state(root, state)

    return note, path, state


def list_agents(root: PathLike) -> list[dict]:
    """Return the registered agents from the ecosystem state."""
    return state_mod.load_state(root).get("agents", [])
