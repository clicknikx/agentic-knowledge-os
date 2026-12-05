"""Markdown/YAML note schema and writer (Phase 1, Task 4).

Every piece of knowledge in the vault is a Markdown file with a small, strict
YAML frontmatter block. This module owns that contract:

* a controlled frontmatter (de)serializer for the subset we emit (scalars,
  ``null``, and flat lists of scalars) -- no third-party YAML dependency,
* a :class:`Note` value object plus :func:`new_note` factory that stamps a
  deterministic ``context_hash`` over the note's semantic content,
* :func:`render` to serialize a note to Markdown, and :func:`parse` to read it
  back,
* :func:`validate` -- a schema check with per-type required fields, and
* :func:`write_note` -- picks the right vault folder for a note ``type`` and
  writes it, refusing to clobber unless asked.

The ``context_hash`` is computed over the normalized ``title`` + ``body`` only
(never the timestamp or the hash itself), so it is stable across re-renders and
changes only when the note's meaning changes. Later tasks use it to detect
edits and to de-duplicate context objects.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from .scaffold import AGENT_DIR, VAULT_DIR

PathLike = Union[str, Path]

FRONTMATTER_FENCE = "---"

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #

#: Note ``type`` -> vault sub-directory (relative to the workspace root).
TYPE_DIRS: dict[str, str] = {
    "idea": f"{AGENT_DIR}/Ideas",
    "intel-report": f"{AGENT_DIR}/Reports",
    "source": f"{AGENT_DIR}/Sources",
    "transcript": f"{AGENT_DIR}/Sources",
    "prompt": f"{AGENT_DIR}/Prompts",
    "memory": f"{AGENT_DIR}/Memory",
    "log": f"{AGENT_DIR}/Logs",
    "agent": f"{AGENT_DIR}/Agents",
    "master-index": f"{AGENT_DIR}/Index",
    "project": f"{VAULT_DIR}/01-Projects",
    "resource": f"{VAULT_DIR}/03-Resources",
    "note": f"{VAULT_DIR}/00-Inbox",
}

#: Folder used when a note's ``type`` is not in :data:`TYPE_DIRS`.
DEFAULT_TYPE_DIR = f"{VAULT_DIR}/00-Inbox"

#: Frontmatter keys every note must carry.
REQUIRED_KEYS: tuple[str, ...] = ("type", "title", "created", "tags", "context_hash")

#: Extra required keys per known note type.
TYPE_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "idea": ("status",),
}

#: Ordering for well-known frontmatter keys; anything else sorts after these.
_KEY_ORDER = ["type", "title", "created", "status", "source", "tags", "context_hash"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def slugify(text: str, *, max_len: int = 80) -> str:
    """Turn ``text`` into a filesystem-safe, lower-case, dash-separated slug."""
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = text.strip("-")
    if len(text) > max_len:
        text = text[:max_len].rstrip("-")
    return text or "untitled"


def _normalize_content(text: str) -> str:
    """Normalize text for hashing: strip trailing ws per line, trim blank ends."""
    lines = [line.rstrip() for line in (text or "").splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def compute_context_hash(title: str, body: str) -> str:
    """Deterministic SHA-256 (hex) over the normalized ``title`` and ``body``."""
    payload = _normalize_content(title) + "\n\n" + _normalize_content(body)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string (seconds precision)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# --------------------------------------------------------------------------- #
# Frontmatter (de)serialization -- controlled subset, no YAML dependency
# --------------------------------------------------------------------------- #

_NEEDS_QUOTING = re.compile(r'^[\s]|[\s]$|[:#\[\]{}",\'&*!|>%@`]|^$')


def _dump_scalar(value: Any) -> str:
    """Serialize a scalar to its YAML representation."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if _NEEDS_QUOTING.search(text) or text.lower() in ("true", "false", "null"):
        escaped = text.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return text


def _order_keys(data: dict) -> list[str]:
    known = [k for k in _KEY_ORDER if k in data]
    rest = sorted(k for k in data if k not in _KEY_ORDER)
    return known + rest


def dump_frontmatter(data: dict) -> str:
    """Serialize a flat mapping to a YAML frontmatter block (no fences).

    Values may be scalars, ``None``, or flat lists of scalars. Lists render in
    block style; empty lists render inline as ``[]``.
    """
    lines: list[str] = []
    for key in _order_keys(data):
        value = data[key]
        if isinstance(value, (list, tuple)):
            if not value:
                lines.append(f"{key}: []")
            else:
                lines.append(f"{key}:")
                lines.extend(f"  - {_dump_scalar(item)}" for item in value)
        else:
            lines.append(f"{key}: {_dump_scalar(value)}")
    return "\n".join(lines)


def _parse_scalar(token: str) -> Any:
    """Parse a single YAML scalar token from our controlled subset."""
    token = token.strip()
    if token == "" or token == "~" or token.lower() == "null":
        return None
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        inner = token[1:-1]
        if token[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        return inner
    low = token.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if re.fullmatch(r"-?\d+", token):
        return int(token)
    if re.fullmatch(r"-?\d+\.\d+", token):
        return float(token)
    return token


def parse_frontmatter(text: str) -> dict:
    """Parse a frontmatter block (fences already stripped) into a mapping."""
    data: dict[str, Any] = {}
    current_list_key: Optional[str] = None
    for raw in text.splitlines():
        if not raw.strip():
            continue
        if current_list_key is not None and raw.lstrip().startswith("- "):
            item = raw.lstrip()[2:]
            data[current_list_key].append(_parse_scalar(item))
            continue
        current_list_key = None
        if ":" not in raw:
            continue
        key, _, value = raw.partition(":")
        key = key.strip()
        value = value.strip()
        if value == "":
            # Either the start of a block list or an explicit empty scalar; we
            # only know once we see the next line, so start an (empty) list.
            data[key] = []
            current_list_key = key
        elif value == "[]":
            data[key] = []
        else:
            data[key] = _parse_scalar(value)
    return data


def split_document(text: str) -> tuple[dict, str]:
    """Split a full note into ``(frontmatter_dict, body)``.

    A note without a leading frontmatter fence yields ``({}, text)``.
    """
    if not text.startswith(FRONTMATTER_FENCE):
        return {}, text
    lines = text.splitlines()
    # lines[0] is the opening fence; find the closing fence.
    for idx in range(1, len(lines)):
        if lines[idx].strip() == FRONTMATTER_FENCE:
            fm_text = "\n".join(lines[1:idx])
            body = "\n".join(lines[idx + 1 :])
            return parse_frontmatter(fm_text), body.lstrip("\n")
    # No closing fence: treat the whole thing as body.
    return {}, text


# --------------------------------------------------------------------------- #
# Note model
# --------------------------------------------------------------------------- #


@dataclass
class Note:
    """An in-memory note: frontmatter fields plus a Markdown body."""

    type: str
    title: str
    body: str = ""
    tags: list[str] = field(default_factory=list)
    created: str = field(default_factory=utc_now_iso)
    extra: dict[str, Any] = field(default_factory=dict)
    context_hash: str = ""

    def __post_init__(self) -> None:
        if not self.context_hash:
            self.context_hash = compute_context_hash(self.title, self.body)

    def frontmatter(self) -> dict:
        """Assemble the ordered frontmatter mapping for this note."""
        fm: dict[str, Any] = {
            "type": self.type,
            "title": self.title,
            "created": self.created,
            "tags": list(self.tags),
            "context_hash": self.context_hash,
        }
        fm.update(self.extra)
        return fm


def new_note(
    note_type: str,
    title: str,
    *,
    body: str = "",
    tags: Optional[list[str]] = None,
    created: Optional[str] = None,
    **extra: Any,
) -> Note:
    """Build a :class:`Note`, stamping ``created`` and ``context_hash``.

    The note ``type`` is always added to ``tags`` (de-duplicated) so notes are
    discoverable by their kind.
    """
    tag_list = list(tags or [])
    if note_type not in tag_list:
        tag_list.insert(0, note_type)
    return Note(
        type=note_type,
        title=title,
        body=body,
        tags=tag_list,
        created=created or utc_now_iso(),
        extra=extra,
    )


def render(note: Note) -> str:
    """Serialize a :class:`Note` to a full Markdown document."""
    fm = dump_frontmatter(note.frontmatter())
    body = note.body.strip("\n")
    parts = [FRONTMATTER_FENCE, fm, FRONTMATTER_FENCE, "", f"# {note.title}"]
    if body:
        parts.extend(["", body])
    return "\n".join(parts) + "\n"


def parse(text: str) -> Note:
    """Parse a full Markdown document into a :class:`Note`."""
    fm, body = split_document(text)
    # Strip a leading H1 that duplicates the title so round-trips are clean.
    title = fm.get("title", "")
    body_lines = body.splitlines()
    if body_lines and title and body_lines[0].strip() == f"# {title}":
        body = "\n".join(body_lines[1:]).lstrip("\n")
    known = {"type", "title", "created", "tags", "context_hash"}
    extra = {k: v for k, v in fm.items() if k not in known}
    return Note(
        type=fm.get("type", ""),
        title=title,
        body=body,
        tags=list(fm.get("tags", []) or []),
        created=fm.get("created", ""),
        extra=extra,
        context_hash=fm.get("context_hash", ""),
    )


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def validate(frontmatter: dict) -> list[str]:
    """Return a list of schema violations for a frontmatter mapping (empty = ok)."""
    errors: list[str] = []

    for key in REQUIRED_KEYS:
        if key not in frontmatter:
            errors.append(f"missing required key: {key}")

    note_type = frontmatter.get("type")
    if note_type is not None and (not isinstance(note_type, str) or not note_type):
        errors.append("type must be a non-empty string")

    title = frontmatter.get("title")
    if title is not None and (not isinstance(title, str) or not title.strip()):
        errors.append("title must be a non-empty string")

    created = frontmatter.get("created")
    if created is not None:
        if not isinstance(created, str):
            errors.append("created must be an ISO-8601 string")
        else:
            try:
                datetime.fromisoformat(created)
            except ValueError:
                errors.append(f"created is not a valid ISO-8601 datetime: {created!r}")

    tags = frontmatter.get("tags")
    if tags is not None:
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            errors.append("tags must be a list of strings")

    chash = frontmatter.get("context_hash")
    if chash is not None:
        if not isinstance(chash, str) or not re.fullmatch(r"[0-9a-f]{64}", chash):
            errors.append("context_hash must be a 64-char hex SHA-256 digest")

    if isinstance(note_type, str):
        for extra_key in TYPE_REQUIRED_FIELDS.get(note_type, ()):
            if extra_key not in frontmatter:
                errors.append(
                    f"type {note_type!r} requires extra key: {extra_key}"
                )

    return errors


def validate_note(note: Note) -> list[str]:
    """Validate a :class:`Note` via its frontmatter mapping."""
    return validate(note.frontmatter())


def validate_document(text: str) -> list[str]:
    """Validate a full Markdown document; reports a missing frontmatter block."""
    fm, _ = split_document(text)
    if not fm:
        return ["no frontmatter block found"]
    return validate(fm)


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #


def dir_for_type(root: PathLike, note_type: str) -> Path:
    """Resolve the vault folder a note of ``note_type`` belongs in."""
    rel = TYPE_DIRS.get(note_type, DEFAULT_TYPE_DIR)
    return Path(root) / rel


def _unique_path(directory: Path, slug: str) -> Path:
    """Return ``directory/<slug>.md``, disambiguating collisions with -N."""
    candidate = directory / f"{slug}.md"
    n = 2
    while candidate.exists():
        candidate = directory / f"{slug}-{n}.md"
        n += 1
    return candidate


def write_note(
    note: Note,
    root: PathLike,
    *,
    filename: Optional[str] = None,
    overwrite: bool = False,
) -> Path:
    """Render and write ``note`` into the correct vault folder for its type.

    Raises :class:`ValueError` if the note fails schema validation, and
    :class:`FileExistsError` if the target exists and ``overwrite`` is false.
    """
    errors = validate_note(note)
    if errors:
        raise ValueError(f"note failed validation: {errors}")

    directory = dir_for_type(root, note.type)
    directory.mkdir(parents=True, exist_ok=True)

    if filename:
        stem = filename[:-3] if filename.endswith(".md") else filename
        target = directory / f"{stem}.md"
        if target.exists() and not overwrite:
            raise FileExistsError(target)
    else:
        target = _unique_path(directory, slugify(note.title))

    target.write_text(render(note), encoding="utf-8")
    return target
