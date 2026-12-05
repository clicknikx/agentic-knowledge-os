"""Persona system (Phase 2, Task 15).

Four assistant personas ship as presets, each bundling a personality, a model
role, a TTS voice, and a HUD colour:

* **JARVIS**  - calm primary orchestrator (default)
* **FRIDAY**  - fast, witty executor
* **EDITH**   - thorough intelligence analyst
* **KAREN**   - blunt critical reviewer

The *active* persona is stored in ``ecosystem_state.json`` so it persists across
commands. Presets are the source of truth, but any of a persona's fields can be
overridden by editing the frontmatter of its vault note under
``05-Agent/Personas/<NAME>/<NAME>.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from . import scaffold
from . import state as state_mod

PathLike = Union[str, Path]

ACTIVE_KEY = "active_persona"


@dataclass
class PersonaSpec:
    """A persona preset (+ any note overrides)."""

    name: str
    role: str
    tone: str
    summary: str
    model: str = "head"  # role alias or model id for the router
    voice: str = ""
    color: str = "#8892b0"
    default: bool = False

    def system_prompt(self) -> str:
        return (
            f"You are {self.name}, the {self.role} of a local Agentic "
            f"Knowledge OS. Speak in a {self.tone} manner. {self.summary} "
            "Be concise and useful. You have access to the user's personal "
            "knowledge vault."
        )

    def to_dict(self, *, active: bool = False) -> dict:
        return {
            "name": self.name,
            "role": self.role,
            "tone": self.tone,
            "model": self.model,
            "voice": self.voice,
            "color": self.color,
            "default": self.default,
            "active": active,
        }


def _preset(name: str, *, model: str, voice: str, color: str) -> PersonaSpec:
    profile = scaffold.PERSONA_PROFILES[name]
    return PersonaSpec(
        name=name,
        role=profile["role"],
        tone=profile["tone"],
        summary=profile["summary"],
        model=model,
        voice=voice,
        color=color,
        default=profile["default"] == "true",
    )


#: The built-in personas, in display order.
PRESETS: dict[str, PersonaSpec] = {
    "JARVIS": _preset("JARVIS", model="head", voice="am_onyx", color="#3BA7FF"),
    "FRIDAY": _preset("FRIDAY", model="head", voice="af_bella", color="#FFB020"),
    "EDITH": _preset("EDITH", model="heavy", voice="af_sarah", color="#37D67A"),
    "KAREN": _preset("KAREN", model="mid", voice="af_nicole", color="#FF5C5C"),
}

DEFAULT_PERSONA = next(
    (name for name, spec in PRESETS.items() if spec.default), "JARVIS"
)

_OVERRIDE_KEYS = ("model", "voice", "color", "role", "tone")


def _read_overrides(root: PathLike) -> dict[str, dict]:
    """Read per-persona frontmatter overrides from the vault persona notes."""
    from . import notes as notes_mod

    overrides: dict[str, dict] = {}
    personas_dir = Path(root) / scaffold.AGENT_DIR / "Personas"
    if not personas_dir.is_dir():
        return overrides
    for md in personas_dir.rglob("*.md"):
        try:
            fm, _ = notes_mod.split_document(md.read_text(encoding="utf-8"))
        except OSError:
            continue
        name = (fm.get("persona") or md.stem).upper()
        picked = {k: fm[k] for k in _OVERRIDE_KEYS if fm.get(k)}
        if picked:
            overrides[name] = picked
    return overrides


def _apply_overrides(spec: PersonaSpec, override: dict) -> PersonaSpec:
    return PersonaSpec(
        name=spec.name,
        role=override.get("role", spec.role),
        tone=override.get("tone", spec.tone),
        summary=spec.summary,
        model=override.get("model", spec.model),
        voice=override.get("voice", spec.voice),
        color=override.get("color", spec.color),
        default=spec.default,
    )


def load_personas(root: PathLike) -> dict[str, PersonaSpec]:
    """Return all personas (presets with any vault-note overrides applied)."""
    overrides = _read_overrides(root)
    result: dict[str, PersonaSpec] = {}
    for name, spec in PRESETS.items():
        result[name] = _apply_overrides(spec, overrides.get(name, {}))
    return result


def get_active_name(root: PathLike) -> str:
    """Name of the currently active persona (default if unset)."""
    state = state_mod.load_state(root)
    return state.get(ACTIVE_KEY) or DEFAULT_PERSONA


def get_persona(root: PathLike, name: Optional[str] = None) -> PersonaSpec:
    """Resolve a persona by ``name`` (case-insensitive), or the active one."""
    personas = load_personas(root)
    target = (name or get_active_name(root)).upper()
    if target not in personas:
        known = ", ".join(personas)
        raise KeyError(f"Unknown persona {name!r}. Known: {known}")
    return personas[target]


def use_persona(root: PathLike, name: str) -> PersonaSpec:
    """Set the active persona and persist it in the ecosystem state."""
    spec = get_persona(root, name)  # validates
    state = state_mod.load_state(root)
    state[ACTIVE_KEY] = spec.name
    state_mod.save_state(root, state)
    return spec


def list_personas(root: PathLike) -> list[tuple[PersonaSpec, bool]]:
    """Return ``(spec, is_active)`` for every persona, in preset order."""
    active = get_active_name(root)
    return [(spec, spec.name == active) for spec in load_personas(root).values()]


def persona_messages(
    spec: PersonaSpec, user_message: str, history: Optional[list[dict]] = None
) -> list[dict]:
    """Build a chat message list with system prompt and prior conversation history."""
    messages = [{"role": "system", "content": spec.system_prompt()}]
    if history:
        for msg in history:
            if isinstance(msg, dict) and "role" in msg and "content" in msg:
                messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})
    return messages
