"""In-memory model registry built from the parsed ``[models]`` config table.

The registry maps logical roles ("head"/"default"/"heavy"/"mid"/"embedding")
and explicit model ids onto :class:`ModelSpec` records, and links each model to
its :class:`ProviderSpec`. It is a pure data structure -- no network, no I/O --
so it is trivially testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# --------------------------------------------------------------------------- #
# Specs
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ProviderSpec:
    """A model provider (backend) definition."""

    name: str
    kind: str
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None


@dataclass(frozen=True)
class ModelSpec:
    """A single model entry in the registry."""

    id: str
    provider: str
    model: str
    role: str
    local: bool = False
    gguf: Optional[str] = None
    context_window: Optional[int] = None
    params: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

#: Logical role aliases accepted by :meth:`ModelRegistry.resolve`.
_ROLE_ALIASES = {"head", "default", "heavy", "mid", "embedding"}


class ModelRegistry:
    """Holds providers, models, and the role -> model-id defaults."""

    def __init__(
        self,
        providers: dict[str, ProviderSpec],
        models: dict[str, ModelSpec],
        *,
        default_head: str,
        heavy_head: str,
        mid_head: str,
        embedding: str,
    ) -> None:
        self.providers = providers
        self.models = models
        self._default_head = default_head
        self._heavy_head = heavy_head
        self._mid_head = mid_head
        self._embedding = embedding

    # -- lookups ----------------------------------------------------------- #

    def get(self, model_id: str) -> ModelSpec:
        """Return the :class:`ModelSpec` for ``model_id`` or raise ``KeyError``."""
        if model_id in self.models:
            return self.models[model_id]

        # Dynamic model resolution for OpenRouter / OmniRoute / OpenAI / custom model strings
        if "/" in model_id:
            provider_name, raw_model = model_id.split("/", 1)
            if provider_name in self.providers:
                spec = ModelSpec(id=model_id, provider=provider_name, model=raw_model, role="head")
                self.models[model_id] = spec
                return spec
            # If provider_name is e.g. meta-llama/llama-3.3-70b:free or anthropic/claude-3.5-sonnet, map to openrouter/omniroute
            for p in ("openrouter", "omniroute", "openai"):
                if p in self.providers:
                    spec = ModelSpec(id=model_id, provider=p, model=model_id, role="head")
                    self.models[model_id] = spec
                    return spec

        known = ", ".join(sorted(self.models)) or "<none>"
        raise KeyError(
            f"Unknown model id {model_id!r}. Known models: {known}"
        ) from None

    def provider_for(self, model_id: str) -> ProviderSpec:
        """Return the :class:`ProviderSpec` backing ``model_id``."""
        spec = self.get(model_id)
        try:
            return self.providers[spec.provider]
        except KeyError:
            known = ", ".join(sorted(self.providers)) or "<none>"
            raise KeyError(
                f"Model {model_id!r} references unknown provider "
                f"{spec.provider!r}. Known providers: {known}"
            ) from None

    # -- role defaults ----------------------------------------------------- #

    def default_head(self) -> ModelSpec:
        return self.get(self._default_head)

    def heavy(self) -> ModelSpec:
        return self.get(self._heavy_head)

    def mid(self) -> ModelSpec:
        return self.get(self._mid_head)

    def embedding_model(self) -> ModelSpec:
        return self.get(self._embedding)

    # -- collections ------------------------------------------------------- #

    def by_role(self, role: str) -> list[ModelSpec]:
        """All models whose ``role`` field equals ``role``."""
        return [m for m in self.models.values() if m.role == role]

    def list_models(self) -> list[ModelSpec]:
        """All models in registration order."""
        return list(self.models.values())

    def local_models(self) -> list[ModelSpec]:
        """Models flagged ``local``."""
        return [m for m in self.models.values() if m.local]

    def resolve(self, name: str) -> ModelSpec:
        """Resolve ``name`` as a logical role alias or an explicit model id."""
        alias = name.lower()
        if alias in _ROLE_ALIASES:
            if alias in ("head", "default"):
                return self.default_head()
            if alias == "heavy":
                return self.heavy()
            if alias == "mid":
                return self.mid()
            if alias == "embedding":
                return self.embedding_model()
        return self.get(name)

    # -- construction ------------------------------------------------------ #

    @classmethod
    def from_config(cls, models_section: dict) -> "ModelRegistry":
        """Build a registry from a parsed ``[models]`` config table."""
        providers: dict[str, ProviderSpec] = {}
        for pname, pspec in (models_section.get("providers") or {}).items():
            providers[pname] = ProviderSpec(
                name=pname,
                kind=pspec.get("kind", ""),
                base_url=pspec.get("base_url"),
                api_key_env=pspec.get("api_key_env"),
            )

        models: dict[str, ModelSpec] = {}
        for entry in models_section.get("registry") or []:
            spec = ModelSpec(
                id=entry["id"],
                provider=entry["provider"],
                model=entry["model"],
                role=entry.get("role", ""),
                local=bool(entry.get("local", False)),
                gguf=entry.get("gguf"),
                context_window=entry.get("context_window"),
                params=dict(entry.get("params", {})),
            )
            models[spec.id] = spec

        return cls(
            providers=providers,
            models=models,
            default_head=models_section.get("default_head", ""),
            heavy_head=models_section.get("heavy_head", ""),
            mid_head=models_section.get("mid_head", ""),
            embedding=models_section.get("embedding", ""),
        )


def default_registry() -> ModelRegistry:
    """Build the registry from the canonical default configuration."""
    from ..config import default_config_dict

    return ModelRegistry.from_config(default_config_dict()["models"])
