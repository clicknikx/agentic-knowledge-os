"""Tests for the GGUF -> Ollama import helper (Phase 1, Task 2)."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from aos.models import default_registry
from aos.models.ollama_import import (
    ImportResult,
    import_gguf,
    import_registry_models,
    render_modelfile,
)


def test_render_modelfile_from_line_and_sorted_params():
    text = render_modelfile(
        "/models/foo.gguf",
        params={"temperature": 0.7, "num_ctx": 8192},
    )
    lines = text.splitlines()
    assert lines[0] == "FROM /models/foo.gguf"
    # PARAMETER lines are sorted by key: num_ctx before temperature.
    param_lines = [ln for ln in lines if ln.startswith("PARAMETER")]
    assert param_lines == [
        "PARAMETER num_ctx 8192",
        "PARAMETER temperature 0.7",
    ]


def test_render_modelfile_includes_system_and_template():
    text = render_modelfile(
        "/models/foo.gguf",
        system="You are helpful.",
        template="{{ .Prompt }}",
    )
    assert 'SYSTEM """You are helpful."""' in text
    assert 'TEMPLATE """{{ .Prompt }}"""' in text


def test_import_gguf_dry_run_writes_modelfile_and_skips_runner(tmp_path):
    runner = mock.Mock()
    gguf = tmp_path / "missing.gguf"  # deliberately absent
    result = import_gguf(
        "mymodel",
        gguf,
        modelfile_dir=tmp_path,
        dry_run=True,
        runner=runner,
    )
    assert result.dry_run is True
    assert result.returncode is None
    assert result.modelfile_path.is_file()
    assert result.command == [
        "ollama",
        "create",
        "mymodel",
        "-f",
        str(result.modelfile_path),
    ]
    runner.assert_not_called()


def test_import_gguf_with_real_file_and_mock_runner(tmp_path):
    gguf = tmp_path / "real.gguf"
    gguf.write_bytes(b"GGUF-dummy")
    runner = mock.Mock(
        return_value=mock.Mock(returncode=0, stdout="created", stderr="")
    )

    result = import_gguf("mymodel", gguf, runner=runner)

    assert result.dry_run is False
    assert result.returncode == 0
    assert result.stdout == "created"
    assert result.command == [
        "ollama",
        "create",
        "mymodel",
        "-f",
        str(result.modelfile_path),
    ]
    assert result.modelfile_path.is_file()
    # Modelfile lives next to the gguf by default.
    assert result.modelfile_path.parent == gguf.parent
    runner.assert_called_once()
    called_args, called_kwargs = runner.call_args
    assert called_args[0] == result.command
    assert called_kwargs.get("capture_output") is True
    assert called_kwargs.get("text") is True


def test_import_gguf_missing_file_raises_when_not_dry_run(tmp_path):
    gguf = tmp_path / "nope.gguf"
    with pytest.raises(FileNotFoundError):
        import_gguf("mymodel", gguf, dry_run=False)


def test_import_registry_models_dry_run_covers_local_gguf(tmp_path):
    runner = mock.Mock()
    reg = default_registry()
    results = import_registry_models(
        reg, tmp_path, dry_run=True, runner=runner
    )
    # Three gemma models declare a gguf; nomic-embed-text does not.
    assert len(results) == 3
    names = {r.name for r in results}
    assert names == {"gemma4-e2b", "gemma4-e4b", "gemma4-12b"}
    for res in results:
        assert res.dry_run is True
        assert res.modelfile_path.is_file()
        assert res.modelfile_path.parent == Path(tmp_path)
    runner.assert_not_called()


def test_import_result_dataclass_fields():
    res = ImportResult(
        name="m",
        modelfile_path=Path("/tmp/m.Modelfile"),
        command=["ollama", "create", "m"],
        dry_run=True,
    )
    assert res.returncode is None
    assert res.stdout == ""
    assert res.stderr == ""
