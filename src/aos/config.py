"""Configuration, secrets, and defaults for the Agentic Knowledge OS.

This module is the single source of truth for the workspace configuration
(``config/aos.toml``) and for secret handling (``.env`` / environment
variables). It is deliberately dependency-free -- it relies only on the stdlib
``tomllib`` (Python 3.11+) for reading TOML -- so it can be imported and tested
without any extras installed.

Layering
--------
Effective configuration is built by deep-merging, in order of increasing
precedence:

1. the built-in defaults (:data:`_DEFAULT_AOS_TOML`), and
2. the workspace's ``config/aos.toml`` (if present).

Secrets are never stored in the config. They are read from a ``.env`` file at
the workspace root (git-ignored) with a fallback to the process environment,
and are always masked before being displayed.
"""

from __future__ import annotations

import copy
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from .scaffold import CONFIG_DIR, DATA_DIR, LOGS_DIR, VAULT_DIR

PathLike = Union[str, Path]

# --------------------------------------------------------------------------- #
# Canonical default configuration
# --------------------------------------------------------------------------- #

#: The canonical default workspace config. This string is both what
#: :func:`ensure_default_config` writes to ``config/aos.toml`` and the source
#: parsed by :func:`default_config_dict`, so the two can never drift apart.
_DEFAULT_AOS_TOML = """\
[workspace]
name = "Agentic Knowledge OS"

[models]
default_head = "gemma4-e2b"
heavy_head = "gemma4-12b"
mid_head = "gemma4-e4b"
embedding = "nomic-embed-text"

[models.providers.ollama]
kind = "ollama"
base_url = "http://localhost:11434"

[models.providers.openai]
kind = "openai"
api_key_env = "OPENAI_API_KEY"

[models.providers.openrouter]
kind = "openai_compatible"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"

[models.providers.omniroute]
kind = "openai_compatible"
base_url = "https://api.omniroute.ai/v1"
api_key_env = "OMNIROUTE_API_KEY"

[[models.registry]]
id = "gemma4-e2b"
provider = "ollama"
model = "gemma4-e2b"
role = "head"
local = true
gguf = "gemma4-e2b.gguf"
context_window = 8192

[[models.registry]]
id = "gemma4-e4b"
provider = "ollama"
model = "gemma4-e4b"
role = "mid"
local = true
gguf = "gemma4-e4b.gguf"

[[models.registry]]
id = "gemma4-12b"
provider = "ollama"
model = "gemma4-12b"
role = "heavy"
local = true
gguf = "gemma4-12b.gguf"

[[models.registry]]
id = "nomic-embed-text"
provider = "ollama"
model = "nomic-embed-text"
role = "embedding"
local = true

[sources]
compliant_tier_enabled = true
social_flagged_tier_enabled = false

[tts]
engine = "kokoro"
"""

#: Placeholder secret file written by :func:`ensure_default_config`. Every key
#: is present but valueless; users copy this to ``.env`` and fill it in.
_ENV_EXAMPLE = """\
# Copy to .env and fill in. .env is git-ignored.

# LLM / voice providers
OPENAI_API_KEY=
OPENROUTER_API_KEY=
OMNIROUTE_API_KEY=
ELEVENLABS_API_KEY=

# Source connectors (all optional; keyless connectors work without these)
GITHUB_TOKEN=
YOUTUBE_API_KEY=
SERPAPI_API_KEY=
PRODUCTHUNT_TOKEN=
"""

CONFIG_FILE = "aos.toml"
ENV_EXAMPLE_FILE = ".env.example"
ENV_FILE = ".env"


def default_config_dict() -> dict:
    """Return a fresh copy of the built-in default configuration as a dict."""
    return tomllib.loads(_DEFAULT_AOS_TOML)


# --------------------------------------------------------------------------- #
# .env parsing + secrets
# --------------------------------------------------------------------------- #


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse ``.env``-style text into a ``{KEY: value}`` mapping.

    Blank lines and ``#`` comments are ignored, as are lines without ``=``. A
    leading ``export`` is stripped. Keys and values are trimmed, and a single
    layer of matching surrounding quotes (``"`` or ``'``) is removed from the
    value.
    """
    result: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        result[key] = value
    return result


def load_dotenv(root: PathLike) -> dict[str, str]:
    """Load and parse ``<root>/.env`` if present, else return an empty mapping."""
    env_path = Path(root) / ENV_FILE
    if env_path.is_file():
        return parse_dotenv(env_path.read_text(encoding="utf-8"))
    return {}


def get_secret(
    name: str, env_mapping: Optional[dict[str, str]] = None
) -> Optional[str]:
    """Resolve a secret by ``name``.

    ``env_mapping`` (typically a parsed ``.env``) takes precedence over the
    process environment. Returns ``None`` when the secret is defined in neither.
    """
    if env_mapping and name in env_mapping:
        return env_mapping[name]
    return os.environ.get(name)


def mask_secret(value: Optional[str]) -> str:
    """Return a display-safe masked form of a secret.

    Short or empty values collapse to ``"****"``. Longer values are shown as
    ``"****"`` followed by their last four characters, so the full secret can
    never be reconstructed from the masked form.
    """
    if not value or len(value) <= 4:
        return "****"
    return "****" + value[-4:]


# --------------------------------------------------------------------------- #
# Deep merge
# --------------------------------------------------------------------------- #


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base`` (override wins)."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


# --------------------------------------------------------------------------- #
# AppConfig
# --------------------------------------------------------------------------- #


@dataclass
class AppConfig:
    """The resolved configuration for a single workspace root.

    Combines the merged config tables (:attr:`data`) with the workspace's
    ``.env`` mapping (:attr:`env`) and exposes convenience accessors for the
    values the rest of the app needs.
    """

    root: Path
    data: dict = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)

    # -- construction ------------------------------------------------------ #

    @classmethod
    def load(cls, root: PathLike) -> "AppConfig":
        """Load config for ``root`` (defaults deep-merged with the file)."""
        base = Path(root).expanduser().resolve()
        merged = default_config_dict()

        config_path = base / CONFIG_DIR / CONFIG_FILE
        if config_path.is_file():
            file_data = tomllib.loads(config_path.read_text(encoding="utf-8"))
            merged = _deep_merge(merged, file_data)

        return cls(root=base, data=merged, env=load_dotenv(base))

    # -- sections ---------------------------------------------------------- #

    @property
    def models_section(self) -> dict:
        return self.data.get("models", {})

    @property
    def workspace_section(self) -> dict:
        return self.data.get("workspace", {})

    @property
    def sources_section(self) -> dict:
        return self.data.get("sources", {})

    @property
    def tts_section(self) -> dict:
        return self.data.get("tts", {})

    @property
    def providers(self) -> dict:
        return self.models_section.get("providers", {})

    # -- model roles ------------------------------------------------------- #

    @property
    def default_head(self) -> str:
        return self.models_section.get("default_head", "")

    @property
    def heavy_head(self) -> str:
        return self.models_section.get("heavy_head", "")

    @property
    def mid_head(self) -> str:
        return self.models_section.get("mid_head", "")

    @property
    def embedding(self) -> str:
        return self.models_section.get("embedding", "")

    # -- sources / tts ----------------------------------------------------- #

    @property
    def sources_compliant_enabled(self) -> bool:
        return bool(self.sources_section.get("compliant_tier_enabled", False))

    @property
    def sources_social_flagged_enabled(self) -> bool:
        return bool(self.sources_section.get("social_flagged_tier_enabled", False))

    @property
    def tts_engine(self) -> str:
        return self.tts_section.get("engine", "")

    # -- resolved paths ---------------------------------------------------- #

    @property
    def vault_dir(self) -> Path:
        return self.root / VAULT_DIR

    @property
    def data_dir(self) -> Path:
        return self.root / DATA_DIR

    @property
    def config_dir(self) -> Path:
        return self.root / CONFIG_DIR

    @property
    def logs_dir(self) -> Path:
        return self.root / LOGS_DIR

    # -- secrets ----------------------------------------------------------- #

    def get_secret(self, name: str) -> Optional[str]:
        """Resolve secret ``name`` from this workspace's ``.env`` then environ."""
        return get_secret(name, self.env)


# --------------------------------------------------------------------------- #
# Bootstrap + display
# --------------------------------------------------------------------------- #


def ensure_default_config(root: PathLike) -> list[str]:
    """Write ``config/aos.toml`` and ``.env.example`` if they are absent.

    Returns the list of relative paths (POSIX-style) that were created; an empty
    list means everything already existed. Never overwrites existing files.
    """
    base = Path(root).expanduser().resolve()
    created: list[str] = []

    config_dir = base / CONFIG_DIR
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / CONFIG_FILE
    if not config_path.exists():
        config_path.write_text(_DEFAULT_AOS_TOML, encoding="utf-8")
        created.append(f"{CONFIG_DIR}/{CONFIG_FILE}")

    env_example_path = base / ENV_EXAMPLE_FILE
    if not env_example_path.exists():
        env_example_path.write_text(_ENV_EXAMPLE, encoding="utf-8")
        created.append(ENV_EXAMPLE_FILE)

    return created


def resolved_summary(cfg: AppConfig) -> dict:
    """Build a JSON-serializable, secret-masked view of ``cfg``.

    Every provider reports whether its secret is present and a masked preview,
    but never the raw secret value.
    """
    providers_summary: dict[str, dict] = {}
    for name, pspec in cfg.providers.items():
        api_key_env = pspec.get("api_key_env")
        present = False
        masked: Optional[str] = None
        if api_key_env:
            secret = cfg.get_secret(api_key_env)
            present = bool(secret)
            masked = mask_secret(secret) if present else None
        providers_summary[name] = {
            "kind": pspec.get("kind"),
            "base_url": pspec.get("base_url"),
            "api_key_env": api_key_env,
            "api_key_present": present,
            "api_key_masked": masked,
        }

    return {
        "root": str(cfg.root),
        "workspace": {"name": cfg.workspace_section.get("name")},
        "models": {
            "default_head": cfg.default_head,
            "heavy_head": cfg.heavy_head,
            "mid_head": cfg.mid_head,
            "embedding": cfg.embedding,
        },
        "providers": providers_summary,
        "sources": {
            "compliant_tier_enabled": cfg.sources_compliant_enabled,
            "social_flagged_tier_enabled": cfg.sources_social_flagged_enabled,
        },
        "tts": {"engine": cfg.tts_engine},
        "paths": {
            "vault": str(cfg.vault_dir),
            "data": str(cfg.data_dir),
            "config": str(cfg.config_dir),
            "logs": str(cfg.logs_dir),
        },
    }
