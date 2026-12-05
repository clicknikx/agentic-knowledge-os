"""Tests for the model router (Phase 1, Task 3).

These tests MUST pass whether or not ``litellm`` is installed: they never import
``litellm`` at module scope and inject fake completion functions so no network
or model backend is ever touched.
"""

from __future__ import annotations

import pytest

from aos.models import default_registry
from aos.models.registry import ModelRegistry, ModelSpec, ProviderSpec
from aos.models.router import ModelRouter, RouteResult, RouterError, _default_completion


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def make_completion(responder):
    """Build a fake completion fn that records calls and delegates to responder.

    ``responder(kwargs)`` may return a value (success) or raise (failure).
    """
    calls: list[dict] = []

    def _fn(**kwargs):
        calls.append(kwargs)
        return responder(kwargs)

    _fn.calls = calls  # type: ignore[attr-defined]
    return _fn


def _cloud_registry() -> ModelRegistry:
    """A tiny registry with a single cloud (openai_compatible) model."""
    providers = {
        "openrouter": ProviderSpec(
            name="openrouter",
            kind="openai_compatible",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
        ),
    }
    models = {
        "cloud": ModelSpec(
            id="cloud",
            provider="openrouter",
            model="meta/llama-3",
            role="heavy",
            local=False,
        ),
    }
    return ModelRegistry(
        providers,
        models,
        default_head="cloud",
        heavy_head="cloud",
        mid_head="cloud",
        embedding="cloud",
    )


def _mixed_registry() -> ModelRegistry:
    """Local head/mid/heavy plus a non-local cloud model."""
    providers = {
        "ollama": ProviderSpec(
            name="ollama", kind="ollama", base_url="http://localhost:11434"
        ),
        "openrouter": ProviderSpec(
            name="openrouter",
            kind="openai_compatible",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
        ),
    }
    models = {
        "head": ModelSpec("head", "ollama", "head", "head", local=True),
        "mid": ModelSpec("mid", "ollama", "mid", "mid", local=True),
        "heavy": ModelSpec("heavy", "ollama", "heavy", "heavy", local=True),
        "cloud": ModelSpec("cloud", "openrouter", "meta/llama-3", "heavy", local=False),
    }
    return ModelRegistry(
        providers,
        models,
        default_head="head",
        heavy_head="heavy",
        mid_head="mid",
        embedding="head",
    )


MESSAGES = [{"role": "user", "content": "hello"}]


# --------------------------------------------------------------------------- #
# head switching
# --------------------------------------------------------------------------- #


def test_default_active_head_and_set_head():
    router = ModelRouter(default_registry())
    assert router.active_head.id == "gemma4-e2b"

    # role alias
    assert router.set_head("heavy").id == "gemma4-12b"
    assert router.active_head.id == "gemma4-12b"

    # explicit id
    assert router.set_head("gemma4-e4b").id == "gemma4-e4b"
    assert router.active_head.id == "gemma4-e4b"


# --------------------------------------------------------------------------- #
# build_call
# --------------------------------------------------------------------------- #


def test_build_call_ollama_head():
    router = ModelRouter(default_registry())
    call = router.build_call(router.registry.get("gemma4-e2b"))
    assert call["model"] == "ollama/gemma4-e2b"
    assert call["api_base"] == "http://localhost:11434"
    assert "api_key" not in call


def test_build_call_openai_compatible_attaches_key_when_secret_present():
    reg = _cloud_registry()
    router = ModelRouter(
        reg,
        secret_lookup=lambda name: "sk-test-123" if name == "OPENROUTER_API_KEY" else None,
    )
    call = router.build_call(reg.get("cloud"))
    assert call["model"].startswith("openai/")
    assert call["api_base"] == "https://openrouter.ai/api/v1"
    assert call["api_key"] == "sk-test-123"


def test_build_call_openai_compatible_omits_key_when_no_secret():
    reg = _cloud_registry()
    router = ModelRouter(reg, secret_lookup=lambda name: None)
    call = router.build_call(reg.get("cloud"))
    assert call["model"].startswith("openai/")
    assert call["api_base"] == "https://openrouter.ai/api/v1"
    assert "api_key" not in call


# --------------------------------------------------------------------------- #
# fallback_chain
# --------------------------------------------------------------------------- #


def test_fallback_chain_default_is_local_head_mid_heavy():
    router = ModelRouter(default_registry())
    assert router.fallback_chain() == ["gemma4-e2b", "gemma4-e4b", "gemma4-12b"]


def test_fallback_chain_appends_cloud_only_when_key_configured():
    reg = _mixed_registry()
    with_key = ModelRouter(
        reg,
        secret_lookup=lambda name: "sk" if name == "OPENROUTER_API_KEY" else None,
    )
    assert with_key.fallback_chain() == ["head", "mid", "heavy", "cloud"]

    without_key = ModelRouter(reg, secret_lookup=lambda name: None)
    assert without_key.fallback_chain() == ["head", "mid", "heavy"]


# --------------------------------------------------------------------------- #
# complete
# --------------------------------------------------------------------------- #


def test_complete_success_on_first_model():
    sentinel = object()
    fn = make_completion(lambda kw: sentinel)
    router = ModelRouter(default_registry(), completion_fn=fn)

    result = router.complete(MESSAGES)

    assert isinstance(result, RouteResult)
    assert result.model_id == "gemma4-e2b"
    assert result.litellm_model == "ollama/gemma4-e2b"
    assert result.response is sentinel
    assert result.attempts == [("gemma4-e2b", "ok")]

    assert len(fn.calls) == 1
    assert fn.calls[0]["model"] == "ollama/gemma4-e2b"
    assert fn.calls[0]["messages"] == MESSAGES


def test_complete_falls_back_to_second_model():
    boom = RuntimeError("head is down")

    def responder(kw):
        if kw["model"] == "ollama/gemma4-e2b":
            raise boom
        return "second-response"

    fn = make_completion(responder)
    router = ModelRouter(default_registry(), completion_fn=fn)

    result = router.complete(MESSAGES)

    assert result.model_id == "gemma4-e4b"
    assert result.litellm_model == "ollama/gemma4-e4b"
    assert result.response == "second-response"
    assert result.attempts[0] == ("gemma4-e2b", repr(boom))
    assert result.attempts[1] == ("gemma4-e4b", "ok")
    assert len(fn.calls) == 2


def test_complete_all_fail_raises_router_error():
    err = RuntimeError("everything is down")
    fn = make_completion(lambda kw: (_ for _ in ()).throw(err))
    router = ModelRouter(default_registry(), completion_fn=fn)

    with pytest.raises(RouterError) as excinfo:
        router.complete(MESSAGES)

    msg = str(excinfo.value)
    for model_id in ("gemma4-e2b", "gemma4-e4b", "gemma4-12b"):
        assert model_id in msg
    assert len(fn.calls) == 3


def test_explicit_model_bypasses_fallback():
    fn = make_completion(lambda kw: "only-one")
    router = ModelRouter(default_registry(), completion_fn=fn)

    result = router.complete(MESSAGES, model="heavy")

    assert result.model_id == "gemma4-12b"
    assert result.attempts == [("gemma4-12b", "ok")]
    assert len(fn.calls) == 1
    assert fn.calls[0]["model"] == "ollama/gemma4-12b"


def test_no_fallback_only_tries_active_head():
    err = RuntimeError("down")
    fn = make_completion(lambda kw: (_ for _ in ()).throw(err))
    router = ModelRouter(default_registry(), completion_fn=fn)

    with pytest.raises(RouterError):
        router.complete(MESSAGES, use_fallback=False)

    assert len(fn.calls) == 1


# --------------------------------------------------------------------------- #
# default completion (litellm-optional)
# --------------------------------------------------------------------------- #


def test_default_completion_depends_on_litellm_availability():
    try:
        import litellm  # noqa: F401

        has_litellm = True
    except ImportError:
        has_litellm = False

    if has_litellm:
        # When litellm is present, the lazy import yields a callable.
        assert callable(_default_completion())
    else:
        # Without litellm the lazy import raises a friendly RouterError.
        with pytest.raises(RouterError):
            _default_completion()
