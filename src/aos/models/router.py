"""Model router with head-switching and fallback (Phase 1, Task 3).

The router turns a logical request ("complete these messages") into concrete
provider calls, choosing which model to try first (the *active head*) and
falling back through the mid/heavy local models -- and, only when a key is
actually configured, cloud providers.

Design constraints
------------------
* The router's *core* -- head switching, building call kwargs, computing the
  fallback ordering, and the ``router plan`` command -- must import and run with
  **no** ``litellm`` installed and with **no** network access.
* ``litellm`` is used *only* as the default completion function, and is imported
  lazily (:func:`_default_completion`) the first time an actual completion call
  is made and no ``completion_fn`` was injected.
* Tests inject fake completion functions; nothing here imports ``litellm`` at
  module top level.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .registry import ModelRegistry, ModelSpec

CompletionFn = Callable[..., Any]
SecretLookup = Callable[[str], Optional[str]]


class RouterError(RuntimeError):
    """Raised when routing cannot produce a successful completion."""


@dataclass
class RouteResult:
    """The outcome of a routed completion call.

    ``attempts`` records every model tried, in order, as a tuple of
    ``(model_id, "ok" | repr(exception))``.
    """

    model_id: str
    litellm_model: str
    response: Any
    attempts: list[tuple[str, str]] = field(default_factory=list)


def _default_completion() -> CompletionFn:
    """Return ``litellm.completion``, importing it lazily.

    Raises :class:`RouterError` with an actionable message if ``litellm`` is not
    installed. This is only ever called when no ``completion_fn`` was injected
    *and* an actual completion is requested, so the router core stays usable
    without ``litellm`` present.
    """
    try:
        from litellm import completion
    except ImportError as exc:  # pragma: no cover - exercised via router tests
        raise RouterError(
            'litellm not installed; install with pip install -e ".[llm]" '
            "or pass completion_fn"
        ) from exc
    return completion


class ModelRouter:
    """Route completion requests across local heads and configured fallbacks."""

    def __init__(
        self,
        registry: ModelRegistry,
        config: Any = None,
        *,
        completion_fn: Optional[CompletionFn] = None,
        secret_lookup: Optional[SecretLookup] = None,
    ) -> None:
        self.registry = registry
        self.config = config
        self.completion_fn = completion_fn
        self._active_head_id = registry.default_head().id

        if secret_lookup is not None:
            self._secret_lookup: SecretLookup = secret_lookup
        elif config is not None:
            self._secret_lookup = config.get_secret
        else:
            self._secret_lookup = lambda _name: None

    # -- head management --------------------------------------------------- #

    @property
    def active_head(self) -> ModelSpec:
        """The model spec currently used as the primary head."""
        return self.registry.get(self._active_head_id)

    def set_head(self, name: str) -> ModelSpec:
        """Switch the active head. ``name`` may be a role alias or a model id."""
        spec = self.registry.resolve(name)
        self._active_head_id = spec.id
        return spec

    # -- call construction ------------------------------------------------- #

    def build_call(self, spec: ModelSpec) -> dict:
        """Build litellm-style call kwargs for ``spec`` from its provider."""
        provider = self.registry.provider_for(spec.id)
        kwargs: dict = {}

        if provider.kind == "ollama":
            model = f"ollama/{spec.model}"
            if provider.base_url:
                kwargs["api_base"] = provider.base_url
        elif provider.kind == "openai":
            model = f"openai/{spec.model}"
        elif provider.kind == "openai_compatible":
            model = f"openai/{spec.model}"
            if provider.base_url:
                kwargs["api_base"] = provider.base_url
        elif provider.kind == "openrouter":
            model = f"openrouter/{spec.model}"
        else:
            model = spec.model

        if provider.api_key_env:
            key = self._secret_lookup(provider.api_key_env)
            if key:
                kwargs["api_key"] = key

        # Per-model params (e.g. temperature) layered on last.
        if spec.params:
            kwargs.update(spec.params)

        return {"model": model, **kwargs}

    # -- fallback ordering ------------------------------------------------- #

    def fallback_chain(self, primary_id: Optional[str] = None) -> list[str]:
        """Compute the ordered list of model ids to attempt.

        Order: the primary (or active head), then the mid and heavy local
        models, then any non-local model whose provider has an ``api_key_env``
        for which a truthy secret is configured. De-duplicated, order preserved.
        """
        chain: list[str] = [primary_id or self._active_head_id]

        for role_spec in (self.registry.mid(), self.registry.heavy()):
            if role_spec.id not in chain:
                chain.append(role_spec.id)

        for spec in self.registry.list_models():
            if spec.id in chain or spec.local:
                continue
            provider = self.registry.provider_for(spec.id)
            if provider.api_key_env and self._secret_lookup(provider.api_key_env):
                chain.append(spec.id)

        return chain

    # -- completion -------------------------------------------------------- #

    def complete(
        self,
        messages: Any,
        *,
        model: Optional[str] = None,
        use_fallback: bool = True,
        **kwargs: Any,
    ) -> RouteResult:
        """Route ``messages`` through the fallback chain until one succeeds.

        When ``model`` is given, only that model is attempted (fallback is
        bypassed). Otherwise the full :meth:`fallback_chain` is used unless
        ``use_fallback`` is ``False``, in which case only the active head runs.
        """
        if model is not None:
            chain = [self.registry.resolve(model).id]
        elif use_fallback:
            chain = self.fallback_chain()
        else:
            chain = [self._active_head_id]

        completion = self.completion_fn or _default_completion()

        attempts: list[tuple[str, str]] = []
        last_exc: Optional[Exception] = None
        for model_id in chain:
            spec = self.registry.get(model_id)
            call = self.build_call(spec)
            call.update(kwargs)
            try:
                resp = completion(messages=messages, **call)
            except Exception as exc:  # noqa: BLE001 - record & continue
                attempts.append((model_id, repr(exc)))
                last_exc = exc
                continue
            attempts.append((model_id, "ok"))
            return RouteResult(
                model_id=model_id,
                litellm_model=call["model"],
                response=resp,
                attempts=attempts,
            )

        raise RouterError(f"All models failed: {attempts}") from last_exc

    def chat(self, prompt: str, **kw: Any) -> RouteResult:
        """Convenience wrapper: complete a single user ``prompt``."""
        messages = [{"role": "user", "content": prompt}]
        return self.complete(messages, **kw)
