"""Tests for configuration, secrets, and defaults (Phase 1, Task 2)."""

from __future__ import annotations

from aos import config


def test_default_config_has_expected_heads_and_embedding():
    cfg = config.default_config_dict()
    models = cfg["models"]
    assert models["default_head"] == "gemma4-e2b"
    assert models["heavy_head"] == "gemma4-12b"
    assert models["mid_head"] == "gemma4-e4b"
    assert models["embedding"] == "nomic-embed-text"


def test_load_without_file_returns_defaults(tmp_path):
    cfg = config.AppConfig.load(tmp_path)
    assert cfg.default_head == "gemma4-e2b"
    assert cfg.heavy_head == "gemma4-12b"
    assert cfg.mid_head == "gemma4-e4b"
    assert cfg.embedding == "nomic-embed-text"
    assert cfg.tts_engine == "kokoro"
    assert cfg.sources_compliant_enabled is True
    assert cfg.sources_social_flagged_enabled is False
    # Resolved paths hang off root.
    assert cfg.vault_dir == cfg.root / "vault"
    assert cfg.data_dir == cfg.root / "data"


def test_file_override_wins(tmp_path):
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "aos.toml").write_text(
        '[tts]\nengine = "xtts"\n', encoding="utf-8"
    )
    cfg = config.AppConfig.load(tmp_path)
    assert cfg.tts_engine == "xtts"
    # Untouched tables still come from defaults.
    assert cfg.default_head == "gemma4-e2b"


def test_parse_dotenv_handles_comments_blanks_and_quotes():
    text = (
        "# a comment\n"
        "\n"
        "OPENAI_API_KEY=sk-plain\n"
        '  QUOTED = "value with spaces"  \n'
        "SINGLE='sq'\n"
        "NOEQUALSLINE\n"
        "EMPTY=\n"
    )
    parsed = config.parse_dotenv(text)
    assert parsed["OPENAI_API_KEY"] == "sk-plain"
    assert parsed["QUOTED"] == "value with spaces"
    assert parsed["SINGLE"] == "sq"
    assert parsed["EMPTY"] == ""
    assert "NOEQUALSLINE" not in parsed
    # Comment/blank lines produce no keys.
    assert "# a comment" not in parsed


def test_get_secret_prefers_env_mapping_then_environ(monkeypatch):
    monkeypatch.delenv("SOME_KEY", raising=False)
    # From the provided .env-style mapping.
    assert config.get_secret("SOME_KEY", {"SOME_KEY": "from-env"}) == "from-env"
    # Falls through to os.environ when not in mapping.
    monkeypatch.setenv("SOME_KEY", "from-environ")
    assert config.get_secret("SOME_KEY", {}) == "from-environ"
    # Mapping takes precedence over os.environ.
    assert config.get_secret("SOME_KEY", {"SOME_KEY": "wins"}) == "wins"
    # Missing everywhere -> None.
    monkeypatch.delenv("SOME_KEY", raising=False)
    assert config.get_secret("SOME_KEY", {}) is None


def test_mask_secret_never_returns_full_value():
    secret = "sk-supersecretvalue1234"
    masked = config.mask_secret(secret)
    assert secret not in masked
    assert masked.endswith("1234")
    # Short/empty values collapse safely.
    assert config.mask_secret("abc") == "****"
    assert config.mask_secret("") == "****"
    assert config.mask_secret(None) == "****"


def test_ensure_default_config_creates_and_is_idempotent(tmp_path):
    created = config.ensure_default_config(tmp_path)
    assert "config/aos.toml" in created
    assert ".env.example" in created
    assert (tmp_path / "config" / "aos.toml").is_file()
    env_example = tmp_path / ".env.example"
    assert env_example.is_file()

    # Second call is a no-op.
    assert config.ensure_default_config(tmp_path) == []


def test_env_example_has_placeholder_keys_but_no_values(tmp_path):
    config.ensure_default_config(tmp_path)
    text = (tmp_path / ".env.example").read_text(encoding="utf-8")
    for key in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "OMNIROUTE_API_KEY",
        "ELEVENLABS_API_KEY",
    ):
        assert f"{key}=" in text
    # No key carries a value: every KEY= line ends right after the '='.
    parsed = config.parse_dotenv(text)
    assert all(value == "" for value in parsed.values())


def test_resolved_summary_masks_secrets(tmp_path, monkeypatch):
    secret = "sk-topsecretvalue0000"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    cfg = config.AppConfig.load(tmp_path)
    summary = config.resolved_summary(cfg)

    # The raw secret must not appear anywhere in the serialized view.
    import json

    blob = json.dumps(summary)
    assert secret not in blob

    openai = summary["providers"]["openai"]
    assert openai["api_key_env"] == "OPENAI_API_KEY"
    assert openai["api_key_present"] is True
    assert openai["api_key_masked"] != secret
    assert openai["api_key_masked"].endswith("0000")


def test_resolved_summary_reports_absent_secret(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg = config.AppConfig.load(tmp_path)
    summary = config.resolved_summary(cfg)
    openrouter = summary["providers"]["openrouter"]
    assert openrouter["api_key_present"] is False
    assert openrouter["api_key_masked"] is None
