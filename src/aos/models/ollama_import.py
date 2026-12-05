"""Import local GGUF weights into Ollama by generating a Modelfile.

The functions here are pure/deterministic where possible so they can be tested
without a real ``ollama`` binary: :func:`render_modelfile` produces text,
:func:`import_gguf` writes that text and shells out through an injectable
``runner`` (defaulting to :func:`subprocess.run`). Tests pass ``dry_run=True``
and/or a mocked runner so the real binary is never invoked.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

PathLike = str | Path


def render_modelfile(
    gguf_path: PathLike,
    *,
    params: Optional[dict] = None,
    system: Optional[str] = None,
    template: Optional[str] = None,
    adapter: Optional[str] = None,
) -> str:
    """Render Ollama ``Modelfile`` text for a local GGUF weight file.

    The ``FROM`` line uses ``gguf_path`` verbatim. ``PARAMETER`` lines are
    emitted one per ``params`` item in sorted-key order for determinism.
    """
    lines: list[str] = [f"FROM {gguf_path}"]

    if params:
        for key in sorted(params):
            lines.append(f"PARAMETER {key} {params[key]}")

    if system:
        lines.append(f'SYSTEM """{system}"""')

    if template:
        lines.append(f'TEMPLATE """{template}"""')

    if adapter:
        lines.append(f"ADAPTER {adapter}")

    return "\n".join(lines) + "\n"


@dataclass
class ImportResult:
    """Outcome of an :func:`import_gguf` call."""

    name: str
    modelfile_path: Path
    command: list[str]
    dry_run: bool
    returncode: Optional[int] = None
    stdout: str = ""
    stderr: str = ""


def import_gguf(
    name: str,
    gguf_path: PathLike,
    *,
    params: Optional[dict] = None,
    system: Optional[str] = None,
    modelfile_dir: Optional[PathLike] = None,
    ollama_bin: str = "ollama",
    dry_run: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> ImportResult:
    """Create an Ollama model ``name`` from a local GGUF file.

    Writes a Modelfile next to the GGUF (or into ``modelfile_dir``) and, unless
    ``dry_run`` is set, invokes ``ollama create``. In ``dry_run`` mode the
    Modelfile is still written for preview but the ``runner`` is never called
    and a missing GGUF is tolerated.
    """
    gguf = Path(gguf_path)

    if not dry_run and not gguf.exists():
        raise FileNotFoundError(f"GGUF file not found: {gguf}")

    out_dir = Path(modelfile_dir) if modelfile_dir is not None else gguf.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    modelfile_path = out_dir / f"{name}.Modelfile"

    modelfile_text = render_modelfile(gguf, params=params, system=system)
    modelfile_path.write_text(modelfile_text, encoding="utf-8")

    command = [ollama_bin, "create", name, "-f", str(modelfile_path)]

    if dry_run:
        return ImportResult(
            name=name,
            modelfile_path=modelfile_path,
            command=command,
            dry_run=True,
            returncode=None,
        )

    completed = runner(command, capture_output=True, text=True)
    return ImportResult(
        name=name,
        modelfile_path=modelfile_path,
        command=command,
        dry_run=False,
        returncode=completed.returncode,
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
    )


def import_registry_models(
    registry,
    models_dir: PathLike,
    *,
    dry_run: bool = False,
    ollama_bin: str = "ollama",
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> list[ImportResult]:
    """Import every local registry model that declares a GGUF file.

    The GGUF path for each model is ``models_dir / spec.gguf``. Local models
    without a ``gguf`` (e.g. pulled-only models) are skipped.
    """
    base = Path(models_dir)
    results: list[ImportResult] = []
    for spec in registry.local_models():
        if not spec.gguf:
            continue
        gguf_path = base / spec.gguf
        results.append(
            import_gguf(
                spec.model,
                gguf_path,
                dry_run=dry_run,
                ollama_bin=ollama_bin,
                runner=runner,
            )
        )
    return results
