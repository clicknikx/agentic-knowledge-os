"""Tests for the model registry (Phase 1, Task 2)."""

from __future__ import annotations

import pytest

from aos.models import default_registry
from aos.models.registry import ModelRegistry


def test_role_defaults_map_to_expected_ids():
    reg = default_registry()
    assert reg.default_head().id == "gemma4-e2b"
    assert reg.heavy().id == "gemma4-12b"
    assert reg.mid().id == "gemma4-e4b"
    assert reg.embedding_model().id == "nomic-embed-text"


def test_resolve_logical_roles_and_ids():
    reg = default_registry()
    assert reg.resolve("head").id == "gemma4-e2b"
    assert reg.resolve("default").id == "gemma4-e2b"
    assert reg.resolve("heavy").id == "gemma4-12b"
    assert reg.resolve("mid").id == "gemma4-e4b"
    assert reg.resolve("embedding").id == "nomic-embed-text"
    # Resolve by explicit id.
    assert reg.resolve("gemma4-12b").id == "gemma4-12b"


def test_get_unknown_raises_keyerror():
    reg = default_registry()
    with pytest.raises(KeyError):
        reg.get("does-not-exist")


def test_providers_have_expected_kinds_and_endpoints():
    reg = default_registry()
    assert set(reg.providers) >= {"ollama", "openai", "openrouter", "omniroute"}

    ollama = reg.providers["ollama"]
    assert ollama.kind == "ollama"
    assert ollama.base_url == "http://localhost:11434"
    assert ollama.api_key_env is None

    openai = reg.providers["openai"]
    assert openai.kind == "openai"
    assert openai.api_key_env == "OPENAI_API_KEY"

    openrouter = reg.providers["openrouter"]
    assert openrouter.kind == "openai_compatible"
    assert openrouter.base_url == "https://openrouter.ai/api/v1"
    assert openrouter.api_key_env == "OPENROUTER_API_KEY"

    omniroute = reg.providers["omniroute"]
    assert omniroute.kind == "openai_compatible"
    assert omniroute.base_url == "https://api.omniroute.ai/v1"
    assert omniroute.api_key_env == "OMNIROUTE_API_KEY"


def test_local_models_include_expected_ids():
    reg = default_registry()
    local_ids = {m.id for m in reg.local_models()}
    assert {"gemma4-e2b", "gemma4-e4b", "gemma4-12b", "nomic-embed-text"} <= local_ids


def test_provider_for_and_by_role():
    reg = default_registry()
    assert reg.provider_for("gemma4-e2b").name == "ollama"
    heads = reg.by_role("head")
    assert [m.id for m in heads] == ["gemma4-e2b"]


def test_context_window_carries_through():
    reg = default_registry()
    assert reg.get("gemma4-e2b").context_window == 8192
    # Models without a context_window default to None.
    assert reg.get("gemma4-e4b").context_window is None


def test_from_config_is_pure():
    from aos.config import default_config_dict

    reg = ModelRegistry.from_config(default_config_dict()["models"])
    assert reg.default_head().id == "gemma4-e2b"
    assert len(reg.list_models()) == 4
