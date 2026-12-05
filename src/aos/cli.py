"""Command-line interface for the Agentic Knowledge OS.

Thin argparse wrapper around the pure functions in :mod:`aos.scaffold`,
:mod:`aos.config`, and :mod:`aos.models`. Kept dependency-free so `aos` works
before any extras are installed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from . import config as config_mod
from . import embeddings as embeddings_mod
from . import evaluate as evaluate_mod
from . import indexer as indexer_mod
from . import agents as agents_mod
from . import brainstorm as brainstorm_mod
from . import hud as hud_mod
from . import loader as loader_mod
from . import master_index as master_mod
from . import media as media_mod
from . import notes as notes_mod
from . import orchestrator as orchestrator_mod
from . import personas as personas_mod
from . import state as state_mod
from . import voice as voice_mod
from . import scaffold
from . import sources as sources_mod
from . import vectorstore as vectorstore_mod
from . import webingest as web_mod
from .models import default_registry
from .models.ollama_import import import_gguf, import_registry_models
from .models.registry import ModelRegistry
from .models.router import ModelRouter, RouterError


def _cmd_init(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()

    if args.check:
        missing = scaffold.missing_paths(root)
        if missing:
            print(f"Workspace incomplete at {root}: {len(missing)} missing path(s)")
            for rel in missing:
                print(f"  - {rel}")
            return 1
        print(f"Workspace OK at {root}")
        return 0

    result = scaffold.init_workspace(root, force=args.force)

    # Scaffold stays pure; config bootstrap is layered on here.
    created_config = config_mod.ensure_default_config(root)

    if (
        result.existed
        and not result.created_anything
        and not created_config
        and not args.force
    ):
        print(f"Workspace already initialized at {root} (nothing to do)")
        return 0

    action = "Re-initialized" if result.existed else "Initialized"
    print(f"{action} {scaffold.WORKSPACE_NAME} workspace at {root}")
    print(
        f"  directories created: {len(result.created_dirs)}"
        f" | files created: {len(result.created_files)}"
    )
    if created_config:
        print(f"  config files created: {', '.join(created_config)}")
    remaining = scaffold.missing_paths(root)
    if remaining:
        print(f"  warning: {len(remaining)} expected path(s) still missing")
        return 1
    return 0


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #


def _cmd_config_init(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    created = config_mod.ensure_default_config(root)
    if created:
        print(f"Created config files under {root}:")
        for rel in created:
            print(f"  + {rel}")
    else:
        print(f"Config already present at {root} (nothing to do)")
    return 0


def _cmd_config_show(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    cfg = config_mod.AppConfig.load(root)
    summary = config_mod.resolved_summary(cfg)
    print(json.dumps(summary, indent=2))
    return 0


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #


def _load_registry(root: Path) -> ModelRegistry:
    cfg = config_mod.AppConfig.load(root)
    return ModelRegistry.from_config(cfg.models_section)


def _cmd_models_list(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    registry = _load_registry(root)

    role_markers = {
        registry._default_head: "default_head",
        registry._heavy_head: "heavy",
        registry._mid_head: "mid",
        registry._embedding: "embedding",
    }

    print(f"Models registered in workspace {root}:")
    header = f"  {'id':<18} {'provider':<10} {'role':<10} {'local':<6} gguf"
    print(header)
    print(f"  {'-' * (len(header) - 2)}")
    for spec in registry.list_models():
        marker = role_markers.get(spec.id, "")
        marker_txt = f"  <- {marker}" if marker else ""
        gguf = spec.gguf or "-"
        print(
            f"  {spec.id:<18} {spec.provider:<10} {spec.role:<10} "
            f"{str(spec.local).lower():<6} {gguf}{marker_txt}"
        )
    return 0


def _cmd_models_import(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    registry = _load_registry(root)
    models_dir = root / "data" / "models" / "gguf"

    if args.all:
        results = import_registry_models(
            registry, models_dir, dry_run=args.dry_run
        )
        if not results:
            print("No local models with GGUF files to import.")
            return 0
        for res in results:
            _print_import_result(res)
        return 0

    if not args.name:
        print("error: a model name is required (or use --all)")
        return 1

    try:
        spec = registry.resolve(args.name)
    except KeyError as exc:
        print(f"error: {exc}")
        return 1

    if args.gguf:
        gguf_path = Path(args.gguf).expanduser()
    elif spec.gguf:
        gguf_path = models_dir / spec.gguf
    else:
        print(
            f"error: model {spec.id!r} has no gguf configured; "
            "pass --gguf PATH explicitly"
        )
        return 1

    res = import_gguf(spec.model, gguf_path, dry_run=args.dry_run)
    _print_import_result(res)
    return 0


def _print_import_result(res) -> None:
    mode = "DRY-RUN" if res.dry_run else f"exit={res.returncode}"
    print(f"[{mode}] {res.name}")
    print(f"  command:   {' '.join(res.command)}")
    print(f"  modelfile: {res.modelfile_path}")
    if not res.dry_run:
        if res.stdout:
            print(f"  stdout: {res.stdout.strip()}")
        if res.stderr:
            print(f"  stderr: {res.stderr.strip()}")


# --------------------------------------------------------------------------- #
# notes
# --------------------------------------------------------------------------- #


def _cmd_note_new(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()

    body = args.body or ""
    if args.body_file:
        body = Path(args.body_file).expanduser().read_text(encoding="utf-8")

    extra: dict = {}
    if args.status:
        extra["status"] = args.status
    if args.source:
        extra["source"] = args.source

    note = notes_mod.new_note(
        args.type,
        args.title,
        body=body,
        tags=args.tag or [],
        **extra,
    )

    if args.stdout:
        print(notes_mod.render(note), end="")
        return 0

    try:
        target = notes_mod.write_note(
            note, root, filename=args.filename, overwrite=args.force
        )
    except FileExistsError as exc:
        print(f"error: refusing to overwrite {exc} (use --force)")
        return 1
    except ValueError as exc:
        print(f"error: {exc}")
        return 1

    rel = target.relative_to(root) if target.is_relative_to(root) else target
    print(f"wrote {note.type} note: {rel}")
    print(f"  context_hash: {note.context_hash}")
    print("  schema: valid")
    return 0


def _cmd_note_validate(args: argparse.Namespace) -> int:
    path = Path(args.file).expanduser().resolve()
    if not path.is_file():
        print(f"error: no such file: {path}")
        return 1
    errors = notes_mod.validate_document(path.read_text(encoding="utf-8"))
    if errors:
        print(f"INVALID: {path}")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(f"VALID: {path}")
    return 0


# --------------------------------------------------------------------------- #
# web ingestion
# --------------------------------------------------------------------------- #


def _cmd_fetch(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    try:
        note, path = web_mod.fetch(
            args.url,
            root,
            engine=args.engine,
            extra_tags=args.tag or [],
            write=not args.stdout,
            overwrite=args.force,
        )
    except FileExistsError as exc:
        print(f"error: refusing to overwrite {exc} (use --force)")
        return 1
    except RuntimeError as exc:
        print(f"error: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - surface fetch/network failures
        print(f"error: failed to fetch {args.url}: {exc}")
        return 1

    if args.stdout:
        print(notes_mod.render(note), end="")
        return 0

    rel = path.relative_to(root) if path.is_relative_to(root) else path
    print(f"fetched {args.url}")
    print(f"  title:        {note.title}")
    print(f"  tags:         {', '.join(note.tags)}")
    print(f"  body length:  {len(note.body)} chars")
    print(f"  wrote source: {rel}")
    return 0


# --------------------------------------------------------------------------- #
# media ingestion (whisper)
# --------------------------------------------------------------------------- #


def _cmd_ingest_video(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    try:
        note, path = media_mod.ingest(
            args.source,
            root,
            engine=args.engine,
            model=args.model,
            extra_tags=args.tag or [],
            write=not args.stdout,
            overwrite=args.force,
        )
    except FileExistsError as exc:
        print(f"error: refusing to overwrite {exc} (use --force)")
        return 1
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - surface transcription/download errors
        print(f"error: failed to ingest {args.source}: {exc}")
        return 1

    if args.stdout:
        print(notes_mod.render(note), end="")
        return 0

    rel = path.relative_to(root) if path.is_relative_to(root) else path
    print(f"ingested {args.source}")
    print(f"  title:           {note.title}")
    print(f"  transcript chars: {len(note.body)}")
    if "language" in note.extra:
        print(f"  language:        {note.extra['language']}")
    print(f"  wrote transcript: {rel}")
    return 0


# --------------------------------------------------------------------------- #
# semantic index / ask
# --------------------------------------------------------------------------- #


def _matched_embedder(cfg, store, requested: str):
    """Pick an embedder that matches an existing index, else resolve fresh.

    Read/incremental commands (ask, evaluate, run, new-agent) must embed with
    the SAME model the index was built with, or vectors won't be comparable.
    """
    embedder_id = getattr(store, "embedder_id", None)
    if embedder_id and store.count() > 0:
        if embedder_id.startswith("hash-"):
            try:
                dim = int(embedder_id.split("-", 1)[1])
                return embeddings_mod.HashingEmbedder(dim=dim)
            except (ValueError, IndexError):
                pass
        else:
            model, base_url = embeddings_mod._ollama_settings(cfg)
            return embeddings_mod.OllamaEmbedder(embedder_id, base_url)
    return embeddings_mod.resolve_embedder(cfg, requested)


def _build_index_backends(root: Path, args: argparse.Namespace, *, match: bool = False):
    cfg = config_mod.AppConfig.load(root)
    store = vectorstore_mod.resolve_store(indexer_mod.index_dir(root), args.store)
    if match:
        embedder = _matched_embedder(cfg, store, args.embedder)
    else:
        embedder = embeddings_mod.resolve_embedder(cfg, args.embedder)
    return cfg, embedder, store


def _cmd_index(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    _cfg, embedder, store = _build_index_backends(root, args)

    stats = indexer_mod.index_workspace(
        root, embedder, store, rebuild=args.rebuild
    )

    if args.json:
        print(json.dumps(stats.as_dict(), indent=2))
        return 0

    print(f"indexed workspace at {root}")
    print(f"  embedder:      {stats.embedder}")
    print(f"  notes seen:    {stats.notes_seen}")
    print(f"  notes indexed: {stats.notes_indexed}")
    print(f"  notes skipped: {stats.notes_skipped} (unchanged)")
    print(f"  chunks added:  {stats.chunks_added}")
    print(f"  total chunks:  {stats.total_chunks}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    _cfg, embedder, store = _build_index_backends(root, args, match=True)

    if store.count() == 0:
        print("index is empty; run `aos index` first.")
        return 1

    try:
        result = indexer_mod.semantic_search(
            args.query, embedder, store, k=args.k
        )
    except ValueError as exc:
        print(f"error: {exc}")
        return 1

    if args.json:
        print(json.dumps(result.to_dict(root), indent=2))
        return 0

    _print_ask_result(result, root)
    return 0


def _print_ask_result(result, root: Path) -> None:
    print(f'ask: "{result.query}"  ({len(result.hits)} matches)')
    for hit in result.hits:
        rec = hit.record
        rel = rec.note_path
        try:
            rel = str(Path(rec.note_path).relative_to(root))
        except ValueError:
            pass
        snippet = rec.text.replace("\n", " ")
        if len(snippet) > 200:
            snippet = snippet[:199] + "\u2026"
        print(f"\n  [{hit.score:.3f}] {rec.note_title}  ({rec.note_type})")
        print(f"    {rel}#chunk{rec.chunk_index}")
        print(f"    {snippet}")


# --------------------------------------------------------------------------- #
# personas + chat
# --------------------------------------------------------------------------- #


def _cmd_persona_list(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    entries = personas_mod.list_personas(root)

    if args.json:
        print(json.dumps([s.to_dict(active=a) for s, a in entries], indent=2))
        return 0

    print("personas:")
    for spec, active in entries:
        marker = " * (active)" if active else ""
        print(f"\n  {spec.name}{marker}")
        print(f"    role:  {spec.role}")
        print(f"    tone:  {spec.tone}")
        print(f"    model: {spec.model} | voice: {spec.voice} | color: {spec.color}")
    return 0


def _cmd_persona_use(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    try:
        spec = personas_mod.use_persona(root, args.name)
    except KeyError as exc:
        print(f"error: {exc}")
        return 1
    print(f"active persona is now {spec.name} ({spec.role})")
    return 0


def _cmd_persona_show(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    try:
        spec = personas_mod.get_persona(root, args.name)
    except KeyError as exc:
        print(f"error: {exc}")
        return 1
    if args.json:
        print(json.dumps(spec.to_dict(), indent=2))
        return 0
    print(f"{spec.name} ({spec.role})")
    print(f"  tone:  {spec.tone}")
    print(f"  model: {spec.model} | voice: {spec.voice} | color: {spec.color}")
    print("  system prompt:")
    print(f"    {spec.system_prompt()}")
    return 0


def _cmd_hud(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    if args.check:
        # Validate the app can be constructed without starting a server.
        try:
            hud_mod.create_app(root)
        except RuntimeError as exc:
            print(f"error: {exc}")
            return 1
        print("HUD app builds OK (fastapi available).")
        return 0

    url = f"http://{args.host}:{args.port}"
    print(f"starting HUD at {url} (Ctrl+C to stop)")
    print("  open this URL in your browser to talk to your personas.")
    if args.open:
        import webbrowser

        webbrowser.open(url)
    try:
        hud_mod.run_server(root, host=args.host, port=args.port)
    except RuntimeError as exc:
        print(f"error: {exc}")
        return 1
    return 0


def _cmd_speak(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    cfg = config_mod.AppConfig.load(root)
    engine = args.engine or cfg.tts_engine
    try:
        result = voice_mod.speak(
            args.text,
            root,
            persona=args.persona,
            engine=engine,
            out_path=args.out,
            secret_lookup=cfg.get_secret,
            tts_engine_default=cfg.tts_engine,
        )
    except KeyError as exc:
        print(f"error: {exc}")
        return 1
    except RuntimeError as exc:
        print(f"error: {exc}")
        return 1

    print(f"spoke as {result.persona} (voice {result.voice}, engine {result.engine})")
    print(f"  wrote audio: {result.out_path}")
    return 0


def _cmd_transcribe(args: argparse.Namespace) -> int:
    path = Path(args.audio).expanduser()
    if not path.is_file():
        print(f"error: no such audio file: {path}")
        return 1
    try:
        text = voice_mod.transcribe_audio(path, model=args.model)
    except RuntimeError as exc:
        print(f"error: {exc}")
        return 1
    print(text)
    return 0


def _cmd_voice(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    audio = Path(args.audio).expanduser()
    if not audio.is_file():
        print(f"error: no such audio file: {audio}")
        return 1

    cfg = config_mod.AppConfig.load(root)
    engine = args.engine or cfg.tts_engine
    try:
        _cfg2, router = _build_router(root)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}")
        return 1

    try:
        turn = voice_mod.voice_turn(
            audio,
            root,
            router,
            persona=args.persona,
            engine=engine,
            out_path=args.out,
            secret_lookup=cfg.get_secret,
            speak_reply=not args.no_speak,
        )
    except (RuntimeError, KeyError) as exc:
        print(f"error: {exc}")
        return 1

    print(f"you said: {turn.question}")
    print(f"{turn.persona} ({turn.model_id}): {turn.reply}")
    if turn.audio_out:
        print(f"  reply audio: {turn.audio_out}")
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    try:
        spec = personas_mod.get_persona(root, args.persona)
    except KeyError as exc:
        print(f"error: {exc}")
        return 1

    _cfg, router = _build_router(root)
    try:
        router.set_head(spec.model)
    except KeyError:
        pass  # persona model not in registry; keep default head

    messages = personas_mod.persona_messages(spec, args.message)
    try:
        result = router.complete(messages, use_fallback=not args.no_fallback)
    except RouterError as exc:
        print(f"error: {exc}")
        print(
            'hint: install the llm extra (pip install -e ".[llm]") and run a '
            "backend like Ollama to chat with a persona."
        )
        return 1

    print(f"{spec.name} ({result.model_id}):")
    print(loader_mod._extract_text(result.response))
    return 0


# --------------------------------------------------------------------------- #
# brainstorm extraction
# --------------------------------------------------------------------------- #


def _cmd_brainstorm(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    write = not args.dry_run

    ideas, paths = brainstorm_mod.brainstorm(
        args.source, root, min_shared=args.min_shared, write=write
    )

    if args.json:
        payload = {
            "count": len(ideas),
            "ideas": [i.to_dict() for i in ideas],
            "written": [
                str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
                for p in paths
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not ideas:
        print("No distinct ideas found in the input.")
        return 0

    print(f"extracted {len(ideas)} distinct idea(s):")
    for i, idea in enumerate(ideas, start=1):
        print(f"\n  {i}. {idea.title}")
        print(f"     {idea.one_liner}")
        if idea.keywords:
            print(f"     keywords: {', '.join(idea.keywords[:6])}")
    if write:
        print(f"\nwrote {len(paths)} idea note(s) to the vault.")
    else:
        print("\n(dry run - no notes written)")
    return 0


# --------------------------------------------------------------------------- #
# orchestration (run) + on-demand agents
# --------------------------------------------------------------------------- #


def _cmd_run(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    cfg, embedder, store = _build_index_backends(root, args, match=True)

    router = None
    if args.llm:
        try:
            _cfg2, router = _build_router(root)
        except Exception:  # noqa: BLE001
            router = None

    result = orchestrator_mod.run_idea(
        root,
        args.query,
        embedder,
        store,
        router=router,
        k=args.k,
        capture_idea=not args.no_capture,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(f'run: "{result.idea}"')
    for step in result.steps:
        print(f"  - {step}")
    if result.idea_note_path:
        print(f"  idea:   {result.idea_note_path}")
    if result.report_path:
        print(f"  report: {result.report_path}")
    if result.master_path:
        print(f"  master: {result.master_path}")
    print(f"  candidates: {result.candidate_count} (judge: {result.judge})")
    return 0


def _cmd_new_agent(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()

    try:
        note, path, _state = agents_mod.new_agent(
            root,
            args.name,
            role=args.role,
            description=args.description or "",
            model=args.model or "",
            color=args.color or "",
            overwrite=args.force,
        )
    except FileExistsError as exc:
        print(f"error: agent note already exists at {exc} (use --force)")
        return 1

    rel = path.relative_to(root) if path.is_relative_to(root) else path
    print(f"created agent '{args.name}'")
    print(f"  note:       {rel}")
    print(f"  role:       {args.role}")
    print("  registered: .aos/ecosystem_state.json")

    if not args.no_index:
        _cfg, embedder, store = _build_index_backends(root, args, match=True)
        stats = indexer_mod.index_workspace(root, embedder, store)
        print(
            f"  indexed:    {stats.notes_indexed} new note(s), "
            f"{stats.total_chunks} chunks (now searchable via `aos ask`)"
        )
    return 0


def _cmd_agent_list(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    agents = agents_mod.list_agents(root)

    if args.json:
        print(json.dumps(agents, indent=2))
        return 0

    if not agents:
        print(f"No agents registered in {root}.")
        return 0
    print(f"{len(agents)} registered agent(s):")
    for a in agents:
        print(f"\n  {a.get('name')}  ({a.get('role', '?')})")
        if a.get("description"):
            print(f"    {a['description']}")
        if a.get("model"):
            print(f"    model: {a['model']}")
        print(f"    note:  {a.get('note_path', '?')}")
    return 0


def _cmd_state_show(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    state = state_mod.load_state(root)
    print(json.dumps(state, indent=2))
    return 0


# --------------------------------------------------------------------------- #
# master index
# --------------------------------------------------------------------------- #


def _cmd_master(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()

    if args.stdout:
        index = master_mod.build_master_index(root)
        print(index.body)
        return 0

    index, path = master_mod.refresh_master_index(root)

    if args.json:
        print(json.dumps(index.to_dict(), indent=2))
        return 0

    rel = path.relative_to(root) if path.is_relative_to(root) else path
    print(f"refreshed master index: {rel}")
    print(f"  notes indexed:  {index.total}")
    counts = ", ".join(f"{v} {k}" for k, v in sorted(index.counts.items()))
    print(f"  by type:        {counts or '(none)'}")
    print(f"  notifications:  {len(index.notifications)}")
    print(f"  proposals:      {len(index.proposals)}")
    return 0


# --------------------------------------------------------------------------- #
# evaluate (idea-to-intel)
# --------------------------------------------------------------------------- #


def _cmd_evaluate(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    cfg, embedder, store = _build_index_backends(root, args, match=True)

    if store.count() == 0:
        print("index is empty; run `aos index` first.")
        return 1

    router = None
    if args.llm:
        try:
            _cfg2, router = _build_router(root)
        except Exception:  # noqa: BLE001 - fall back to heuristic judge
            router = None

    try:
        report = evaluate_mod.evaluate_idea(
            args.query, embedder, store, k=args.k, router=router
        )
    except ValueError as exc:
        print(f"error: {exc}")
        return 1

    if args.json:
        print(json.dumps(report.to_dict(root), indent=2))
    else:
        print(f'evaluate: "{report.idea}"  (judge: {report.judge})')
        if not report.items:
            print("  no related material in the vault yet.")
        for rank, item in enumerate(report.items, start=1):
            d = item.to_dict(root)
            print(
                f"\n  {rank}. [{d['combined']:.2f}] {d['title']}  ({d['type']})"
            )
            print(
                f"     sim {d['similarity']:.2f} | relevance "
                f"{d['relevance']:.0f}/10"
            )
            print(f"     why: {d['why']}")
            print(f"     source: {d['path']}")

    if args.save and report.items:
        note = evaluate_mod.build_report_note(report, root)
        path = notes_mod.write_note(note, root)
        rel = path.relative_to(root) if path.is_relative_to(root) else path
        print(f"\nsaved report: {rel}")
    return 0


# --------------------------------------------------------------------------- #
# search (source connectors)
# --------------------------------------------------------------------------- #


def _render_search_report_md(report) -> str:
    """Render a search report as Markdown grouped by source (for a note body)."""
    lines: list[str] = []
    for source, hits in report.by_source.items():
        if not hits:
            continue
        lines.append(f"## {source}")
        lines.append("")
        for hit in hits:
            snippet = f" - {hit.snippet}" if hit.snippet else ""
            lines.append(f"- [{hit.title}]({hit.url}){snippet}")
        lines.append("")
    if report.skipped:
        lines.append("## Skipped sources")
        lines.append("")
        for name, reason in report.skipped.items():
            lines.append(f"- {name}: {reason}")
        lines.append("")
    return "\n".join(lines).strip()


def _cmd_search(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    cfg = config_mod.AppConfig.load(root)

    broad = args.broad or cfg.sources_social_flagged_enabled
    router = sources_mod.build_default_router(
        secret_lookup=cfg.get_secret,
        compliant_enabled=cfg.sources_compliant_enabled,
        broad_enabled=broad,
    )

    sources = (
        [s.strip() for s in args.source.split(",") if s.strip()]
        if args.source
        else None
    )
    report = router.search(args.query, limit=args.limit, sources=sources)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    print(f'search: "{report.query}"  ({len(report.results)} results)')
    print(f"sources queried: {', '.join(report.sources_queried) or '(none)'}")
    if report.skipped:
        skipped = ", ".join(f"{n} ({r})" for n, r in report.skipped.items())
        print(f"skipped: {skipped}")
    if report.errors:
        errs = ", ".join(f"{n}: {e}" for n, e in report.errors.items())
        print(f"errors:  {errs}")

    for source, hits in report.by_source.items():
        if not hits:
            continue
        print(f"\n[{source}]")
        for hit in hits:
            print(f"  - {hit.title}")
            print(f"    {hit.url}")
            if hit.snippet:
                print(f"    {hit.snippet}")

    if args.save:
        note = notes_mod.new_note(
            "intel-report",
            f"Search: {args.query}",
            body=_render_search_report_md(report),
            tags=["search"],
            source=f"aos-search:{args.query}",
        )
        path = notes_mod.write_note(note, root)
        rel = path.relative_to(root) if path.is_relative_to(root) else path
        print(f"\nsaved report: {rel}")
    return 0


# --------------------------------------------------------------------------- #
# idea / project loading
# --------------------------------------------------------------------------- #


def _render_context_list(
    objs: list, root: Path, *, as_json: bool, kind: str
) -> int:
    if as_json:
        print(json.dumps([o.to_dict(root) for o in objs], indent=2))
        return 0

    if not objs:
        print(f"No {kind}s found under {root}.")
        return 0

    print(f"{len(objs)} {kind}(s) under {root}:")
    for obj in objs:
        status = obj.status or "-"
        rel = (
            obj.source_path.relative_to(root)
            if obj.source_path.is_relative_to(root)
            else obj.source_path
        )
        print(f"\n  {obj.title}")
        print(f"    status:   {status}")
        if obj.summary:
            print(f"    summary:  {obj.summary}")
        if obj.keywords:
            print(f"    keywords: {', '.join(obj.keywords)}")
        print(f"    file:     {rel}")
    return 0


def _maybe_router(root: Path, use_llm: bool):
    if not use_llm:
        return None
    try:
        _cfg, router = _build_router(root)
        return router
    except Exception:  # noqa: BLE001 - fall back to heuristic silently
        return None


def _cmd_idea_list(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    router = _maybe_router(root, args.llm)
    objs = loader_mod.load_ideas(root, router=router)
    return _render_context_list(objs, root, as_json=args.json, kind="idea")


def _cmd_project_list(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    router = _maybe_router(root, args.llm)
    objs = loader_mod.load_projects(root, router=router)
    return _render_context_list(objs, root, as_json=args.json, kind="project")


# --------------------------------------------------------------------------- #
# router
# --------------------------------------------------------------------------- #


def _build_router(root: Path) -> tuple[config_mod.AppConfig, ModelRouter]:
    cfg = config_mod.AppConfig.load(root)
    registry = ModelRegistry.from_config(cfg.models_section)
    router = ModelRouter(registry, config=cfg)
    return cfg, router


def _cmd_router_plan(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    cfg, router = _build_router(root)

    if args.head:
        try:
            router.set_head(args.head)
        except KeyError as exc:
            print(f"error: {exc}")
            return 1

    print(f"active head: {router.active_head.id}")
    chain = router.fallback_chain()
    print(f"fallback chain: {chain}")
    print("plan (no network calls):")
    for model_id in chain:
        spec = router.registry.get(model_id)
        call = router.build_call(spec)
        model_str = call.pop("model")
        # Mask any secret before display; never print raw api keys.
        if "api_key" in call:
            call["api_key"] = config_mod.mask_secret(call["api_key"])
        extras = ", ".join(f"{k}={v!r}" for k, v in call.items()) or "(none)"
        print(f"  - {model_id}: model={model_str} | kwargs: {extras}")
    return 0


def _cmd_router_chat(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    _cfg, router = _build_router(root)

    if args.head:
        try:
            router.set_head(args.head)
        except KeyError as exc:
            print(f"error: {exc}")
            return 1

    try:
        result = router.chat(args.message, use_fallback=not args.no_fallback)
    except RouterError as exc:
        print(f"error: {exc}")
        print(
            'hint: install the llm extra with '
            'pip install -e ".[llm]" and ensure a backend (e.g. Ollama) '
            "is running."
        )
        return 1

    print(f"model: {result.model_id} ({result.litellm_model})")
    print(f"attempts: {result.attempts}")
    print(result.response)
    return 0


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #


def _add_path_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "path",
        nargs="?",
        default=".",
        help="Workspace directory (default: current directory)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aos",
        description="Local Agentic Knowledge OS",
    )
    parser.add_argument(
        "--version", action="version", version=f"aos {__version__}"
    )

    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # init ---------------------------------------------------------------- #
    p_init = sub.add_parser(
        "init",
        help="Initialize a workspace (PARA+Agent vault + data dirs + config)",
        description="Create or repair the workspace directory tree.",
    )
    p_init.add_argument(
        "path",
        nargs="?",
        default=".",
        help="Target directory (default: current directory)",
    )
    p_init.add_argument(
        "--force",
        action="store_true",
        help="Rewrite seed files and marker even if they already exist",
    )
    p_init.add_argument(
        "--check",
        action="store_true",
        help="Report missing paths without creating anything",
    )
    p_init.set_defaults(func=_cmd_init)

    # config -------------------------------------------------------------- #
    p_config = sub.add_parser(
        "config",
        help="Manage workspace configuration",
        description="Bootstrap and inspect the workspace configuration.",
    )
    config_sub = p_config.add_subparsers(dest="config_command", metavar="<subcommand>")

    p_config_init = config_sub.add_parser(
        "init",
        help="Write config/aos.toml and .env.example if missing",
    )
    _add_path_arg(p_config_init)
    p_config_init.set_defaults(func=_cmd_config_init)

    p_config_show = config_sub.add_parser(
        "show",
        help="Print the resolved configuration as JSON (secrets masked)",
    )
    _add_path_arg(p_config_show)
    p_config_show.set_defaults(func=_cmd_config_show)

    p_config.set_defaults(func=_config_dispatch)

    # models -------------------------------------------------------------- #
    p_models = sub.add_parser(
        "models",
        help="Inspect and import models",
        description="List registered models and import local GGUF weights.",
    )
    models_sub = p_models.add_subparsers(dest="models_command", metavar="<subcommand>")

    p_models_list = models_sub.add_parser(
        "list",
        help="List registered models and role defaults",
    )
    _add_path_arg(p_models_list)
    p_models_list.set_defaults(func=_cmd_models_list)

    p_models_import = models_sub.add_parser(
        "import",
        help="Import a local GGUF model into Ollama (via a generated Modelfile)",
    )
    p_models_import.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Model id or logical role (head/heavy/mid/embedding)",
    )
    _add_path_arg(p_models_import)
    p_models_import.add_argument(
        "--gguf",
        default=None,
        help="Explicit path to the GGUF file (overrides the configured path)",
    )
    p_models_import.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the Modelfile and print the command without calling ollama",
    )
    p_models_import.add_argument(
        "--all",
        action="store_true",
        help="Import every local registry model that has a GGUF file",
    )
    p_models_import.set_defaults(func=_cmd_models_import)

    p_models.set_defaults(func=_models_dispatch)

    # note ---------------------------------------------------------------- #
    p_note = sub.add_parser(
        "note",
        help="Create and validate schema-compliant vault notes",
        description="Write frontmatter+context_hash notes and validate them.",
    )
    note_sub = p_note.add_subparsers(dest="note_command", metavar="<subcommand>")

    p_note_new = note_sub.add_parser(
        "new",
        help="Write a new note (frontmatter + context_hash) into the vault",
    )
    p_note_new.add_argument(
        "--type",
        default="note",
        help="Note type (idea, intel-report, source, note, ...)",
    )
    p_note_new.add_argument("--title", required=True, help="Note title")
    p_note_new.add_argument(
        "--tag",
        action="append",
        default=[],
        help="Add a tag (repeatable)",
    )
    p_note_new.add_argument("--body", default=None, help="Note body (Markdown)")
    p_note_new.add_argument(
        "--body-file", default=None, help="Read the body from a file"
    )
    p_note_new.add_argument(
        "--status", default=None, help="status field (required for idea notes)"
    )
    p_note_new.add_argument("--source", default=None, help="source field")
    p_note_new.add_argument(
        "--filename", default=None, help="Explicit filename (default: slug of title)"
    )
    p_note_new.add_argument(
        "--stdout",
        action="store_true",
        help="Print the rendered note instead of writing it",
    )
    p_note_new.add_argument(
        "--force", action="store_true", help="Overwrite an existing file"
    )
    _add_path_arg(p_note_new)
    p_note_new.set_defaults(func=_cmd_note_new)

    p_note_validate = note_sub.add_parser(
        "validate",
        help="Validate a note file against the schema",
    )
    p_note_validate.add_argument("file", help="Path to the note to validate")
    p_note_validate.set_defaults(func=_cmd_note_validate)

    p_note.set_defaults(func=_note_dispatch)

    # fetch --------------------------------------------------------------- #
    p_fetch = sub.add_parser(
        "fetch",
        help="Fetch a URL and write it as a clean, tagged source note",
        description="Ingest a web page into the vault as Markdown.",
    )
    p_fetch.add_argument("url", help="URL to fetch")
    _add_path_arg(p_fetch)
    p_fetch.add_argument(
        "--engine",
        choices=["auto", "simple", "crawl4ai"],
        default="auto",
        help="Fetch engine (default: auto -> crawl4ai if installed, else simple)",
    )
    p_fetch.add_argument(
        "--tag", action="append", default=[], help="Extra tag (repeatable)"
    )
    p_fetch.add_argument(
        "--stdout",
        action="store_true",
        help="Print the rendered note instead of writing it",
    )
    p_fetch.add_argument(
        "--force", action="store_true", help="Overwrite an existing source note"
    )
    p_fetch.set_defaults(func=_cmd_fetch)

    # search -------------------------------------------------------------- #
    p_search = sub.add_parser(
        "search",
        help="Search compliant sources (HN, GitHub, Reddit, YouTube, Google, PH)",
        description="Fan a query across source connectors and aggregate results.",
    )
    p_search.add_argument("query", help="Search query (an idea, topic, or phrase)")
    _add_path_arg(p_search)
    p_search.add_argument(
        "--limit", type=int, default=5, help="Max results per source (default: 5)"
    )
    p_search.add_argument(
        "--source",
        default=None,
        help="Comma-separated connector names to restrict to (e.g. hackernews,github)",
    )
    p_search.add_argument(
        "--broad",
        action="store_true",
        help="Enable the broad (flagged) tier for this run (Task 8)",
    )
    p_search.add_argument(
        "--json", action="store_true", help="Emit JSON instead of a table"
    )
    p_search.add_argument(
        "--save",
        action="store_true",
        help="Save the results as an intel-report note in the vault",
    )
    p_search.set_defaults(func=_cmd_search)

    # ingest-video -------------------------------------------------------- #
    p_ingest = sub.add_parser(
        "ingest-video",
        help="Transcribe media (URL or file) into a transcript note",
        description="Whisper-transcribe audio/video, or parse a subtitle file.",
    )
    p_ingest.add_argument(
        "source", help="Media URL, local audio/video file, or .srt/.vtt/.txt file"
    )
    _add_path_arg(p_ingest)
    p_ingest.add_argument(
        "--engine",
        choices=["auto", "faster-whisper"],
        default="auto",
        help="Transcription engine (default: auto)",
    )
    p_ingest.add_argument(
        "--model",
        default="large-v3",
        help="Whisper model size (tiny/base/small/medium/large/large-v3; default: large-v3)",
    )
    p_ingest.add_argument(
        "--tag", action="append", default=[], help="Extra tag (repeatable)"
    )
    p_ingest.add_argument(
        "--stdout",
        action="store_true",
        help="Print the transcript note instead of writing it",
    )
    p_ingest.add_argument(
        "--force", action="store_true", help="Overwrite an existing note"
    )
    p_ingest.set_defaults(func=_cmd_ingest_video)

    # index --------------------------------------------------------------- #
    def _add_index_backend_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--embedder",
            choices=["auto", "hash", "ollama"],
            default="auto",
            help="Embedder (auto=Ollama if reachable, else hash; default: auto)",
        )
        p.add_argument(
            "--store",
            choices=["auto", "json", "lancedb"],
            default="auto",
            help="Vector store (auto=LanceDB if installed, else json)",
        )

    p_index = sub.add_parser(
        "index",
        help="Embed vault notes into the semantic index",
        description="Build or refresh the vector index over the vault.",
    )
    _add_path_arg(p_index)
    _add_index_backend_args(p_index)
    p_index.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear and rebuild the index from scratch",
    )
    p_index.add_argument(
        "--json", action="store_true", help="Emit stats as JSON"
    )
    p_index.set_defaults(func=_cmd_index)

    # ask ----------------------------------------------------------------- #
    p_ask = sub.add_parser(
        "ask",
        help="Semantic search over the indexed vault",
        description="Embed a query and return the most similar note chunks.",
    )
    p_ask.add_argument("query", help="Question or phrase to search for")
    _add_path_arg(p_ask)
    _add_index_backend_args(p_ask)
    p_ask.add_argument(
        "-k", type=int, default=5, help="Number of results (default: 5)"
    )
    p_ask.add_argument(
        "--json", action="store_true", help="Emit results as JSON"
    )
    p_ask.set_defaults(func=_cmd_ask)

    # evaluate ------------------------------------------------------------ #
    p_eval = sub.add_parser(
        "evaluate",
        help="Evaluate an idea against the vault: what helps + why (ranked)",
        description="Rank indexed notes by how much they help develop an idea.",
    )
    p_eval.add_argument("query", help="The idea to evaluate")
    _add_path_arg(p_eval)
    _add_index_backend_args(p_eval)
    p_eval.add_argument(
        "-k", type=int, default=5, help="Number of candidates (default: 5)"
    )
    p_eval.add_argument(
        "--llm",
        action="store_true",
        help="Use the heavy (12B) model to judge relevance (else heuristic)",
    )
    p_eval.add_argument(
        "--json", action="store_true", help="Emit the report as JSON"
    )
    p_eval.add_argument(
        "--save",
        action="store_true",
        help="Save the evaluation as an intel-report note",
    )
    p_eval.set_defaults(func=_cmd_evaluate)

    # master -------------------------------------------------------------- #
    p_master = sub.add_parser(
        "master",
        help="Refresh VAULT-MASTER-INDEX.md (notifications + integration proposals)",
        description="Regenerate the master index note from the vault.",
    )
    _add_path_arg(p_master)
    p_master.add_argument(
        "--stdout",
        action="store_true",
        help="Print the rendered index instead of writing it",
    )
    p_master.add_argument(
        "--json", action="store_true", help="Emit a summary as JSON"
    )
    p_master.set_defaults(func=_cmd_master)

    # brainstorm ---------------------------------------------------------- #
    p_brain = sub.add_parser(
        "brainstorm",
        help="Extract distinct idea notes from a ramble / transcript",
        description="Cluster + dedupe a stream of thoughts into idea notes.",
    )
    p_brain.add_argument(
        "source", help="Raw text, or a path to a .txt/.md/.srt/.vtt transcript"
    )
    _add_path_arg(p_brain)
    p_brain.add_argument(
        "--min-shared",
        type=int,
        default=2,
        help="Keywords two sentences must share to join an idea (default: 2)",
    )
    p_brain.add_argument(
        "--dry-run",
        action="store_true",
        help="Show extracted ideas without writing notes",
    )
    p_brain.add_argument("--json", action="store_true", help="Emit JSON")
    p_brain.set_defaults(func=_cmd_brainstorm)

    # persona ------------------------------------------------------------- #
    p_persona = sub.add_parser(
        "persona",
        help="Manage assistant personas (JARVIS/FRIDAY/EDITH/KAREN)",
        description="List, inspect, and switch the active persona.",
    )
    persona_sub = p_persona.add_subparsers(
        dest="persona_command", metavar="<subcommand>"
    )

    p_persona_list = persona_sub.add_parser("list", help="List personas")
    _add_path_arg(p_persona_list)
    p_persona_list.add_argument("--json", action="store_true", help="Emit JSON")
    p_persona_list.set_defaults(func=_cmd_persona_list)

    p_persona_use = persona_sub.add_parser("use", help="Switch the active persona")
    p_persona_use.add_argument("name", help="Persona name (case-insensitive)")
    _add_path_arg(p_persona_use)
    p_persona_use.set_defaults(func=_cmd_persona_use)

    p_persona_show = persona_sub.add_parser("show", help="Show a persona's details")
    p_persona_show.add_argument(
        "name", nargs="?", default=None, help="Persona name (default: active)"
    )
    _add_path_arg(p_persona_show)
    p_persona_show.add_argument("--json", action="store_true", help="Emit JSON")
    p_persona_show.set_defaults(func=_cmd_persona_show)

    p_persona.set_defaults(func=_persona_dispatch)

    # chat ---------------------------------------------------------------- #
    p_chat = sub.add_parser(
        "chat",
        help="Chat with the active (or chosen) persona via the model router",
        description="Send a message to a persona (requires the llm extra + backend).",
    )
    p_chat.add_argument("-m", "--message", required=True, help="Message to send")
    _add_path_arg(p_chat)
    p_chat.add_argument(
        "--persona", default=None, help="Persona to use (default: active)"
    )
    p_chat.add_argument(
        "--no-fallback", action="store_true", help="Only try the persona's head"
    )
    p_chat.set_defaults(func=_cmd_chat)

    # speak / transcribe / voice ------------------------------------------ #
    p_speak = sub.add_parser(
        "speak",
        help="Synthesize speech for text in a persona's voice (TTS)",
        description="Text-to-speech using the persona's voice.",
    )
    p_speak.add_argument("text", help="Text to speak")
    _add_path_arg(p_speak)
    p_speak.add_argument("--persona", default=None, help="Persona (default: active)")
    p_speak.add_argument(
        "--engine",
        choices=list(voice_mod.VOICE_ENGINES),
        default=None,
        help="TTS engine (default: from config, kokoro)",
    )
    p_speak.add_argument("--out", default=None, help="Output audio path")
    p_speak.set_defaults(func=_cmd_speak)

    p_transcribe = sub.add_parser(
        "transcribe",
        help="Transcribe an audio file to text (Whisper STT)",
        description="Speech-to-text for a local audio file.",
    )
    p_transcribe.add_argument("audio", help="Path to an audio file")
    p_transcribe.add_argument("--model", default="large-v3", help="Whisper model size")
    p_transcribe.set_defaults(func=_cmd_transcribe)

    p_voice = sub.add_parser(
        "voice",
        help="One spoken turn: transcribe audio -> persona reply -> speak it",
        description="Full voice loop (needs whisper + a TTS engine + a backend).",
    )
    p_voice.add_argument("audio", help="Path to the recorded question audio")
    _add_path_arg(p_voice)
    p_voice.add_argument("--persona", default=None, help="Persona (default: active)")
    p_voice.add_argument(
        "--engine",
        choices=list(voice_mod.VOICE_ENGINES),
        default=None,
        help="TTS engine for the reply",
    )
    p_voice.add_argument("--out", default=None, help="Reply audio output path")
    p_voice.add_argument(
        "--no-speak", action="store_true", help="Skip synthesizing the reply audio"
    )
    p_voice.set_defaults(func=_cmd_voice)

    # hud ----------------------------------------------------------------- #
    p_hud = sub.add_parser(
        "hud",
        help="Serve the visual HUD (reactive orb + WebSocket chat)",
        description="Run the FastAPI + WebSocket HUD frontend.",
    )
    _add_path_arg(p_hud)
    p_hud.add_argument("--host", default=hud_mod.DEFAULT_HOST, help="Bind host")
    p_hud.add_argument(
        "--port", type=int, default=hud_mod.DEFAULT_PORT, help="Bind port"
    )
    p_hud.add_argument(
        "--open", action="store_true", help="Open the HUD in a browser"
    )
    p_hud.add_argument(
        "--check",
        action="store_true",
        help="Verify the app builds without starting the server",
    )
    p_hud.set_defaults(func=_cmd_hud)

    # run (orchestration) ------------------------------------------------- #
    p_run = sub.add_parser(
        "run",
        help="One command: idea -> capture -> index -> evaluate -> report",
        description="Chain the full Phase 1 loop for an idea.",
    )
    p_run.add_argument("query", help="The idea to run through the loop")
    _add_path_arg(p_run)
    _add_index_backend_args(p_run)
    p_run.add_argument("-k", type=int, default=5, help="Candidates to evaluate")
    p_run.add_argument(
        "--llm", action="store_true", help="Use the heavy model to judge relevance"
    )
    p_run.add_argument(
        "--no-capture",
        action="store_true",
        help="Do not create an idea note for the query",
    )
    p_run.add_argument("--json", action="store_true", help="Emit JSON")
    p_run.set_defaults(func=_cmd_run)

    # new-agent ----------------------------------------------------------- #
    p_new_agent = sub.add_parser(
        "new-agent",
        help="Scaffold an on-demand agent note and register it",
        description="Create an agent note and register it in the ecosystem state.",
    )
    p_new_agent.add_argument("name", help="Agent name")
    _add_path_arg(p_new_agent)
    _add_index_backend_args(p_new_agent)
    p_new_agent.add_argument("--role", default=agents_mod.DEFAULT_ROLE, help="Agent role")
    p_new_agent.add_argument("--description", default=None, help="Agent description")
    p_new_agent.add_argument("--model", default=None, help="Preferred model id")
    p_new_agent.add_argument("--color", default=None, help="Persona colour")
    p_new_agent.add_argument(
        "--no-index",
        action="store_true",
        help="Skip indexing the new agent note (it won't be searchable yet)",
    )
    p_new_agent.add_argument(
        "--force", action="store_true", help="Overwrite an existing agent note"
    )
    p_new_agent.set_defaults(func=_cmd_new_agent)

    # agent --------------------------------------------------------------- #
    p_agent = sub.add_parser(
        "agent",
        help="Inspect registered on-demand agents",
        description="List agents registered in the ecosystem state.",
    )
    agent_sub = p_agent.add_subparsers(dest="agent_command", metavar="<subcommand>")
    p_agent_list = agent_sub.add_parser("list", help="List registered agents")
    _add_path_arg(p_agent_list)
    p_agent_list.add_argument("--json", action="store_true", help="Emit JSON")
    p_agent_list.set_defaults(func=_cmd_agent_list)
    p_agent.set_defaults(func=_agent_dispatch)

    # state --------------------------------------------------------------- #
    p_state = sub.add_parser(
        "state",
        help="Inspect the ecosystem state (ecosystem_state.json)",
        description="Show the workspace ecosystem state.",
    )
    state_sub = p_state.add_subparsers(dest="state_command", metavar="<subcommand>")
    p_state_show = state_sub.add_parser("show", help="Print ecosystem_state.json")
    _add_path_arg(p_state_show)
    p_state_show.set_defaults(func=_cmd_state_show)
    p_state.set_defaults(func=_state_dispatch)

    # idea ---------------------------------------------------------------- #
    p_idea = sub.add_parser(
        "idea",
        help="Load and list idea notes as context objects",
        description="Load idea notes into context objects (keyword-extracted).",
    )
    idea_sub = p_idea.add_subparsers(dest="idea_command", metavar="<subcommand>")

    p_idea_list = idea_sub.add_parser("list", help="List all idea notes")
    _add_path_arg(p_idea_list)
    p_idea_list.add_argument(
        "--json", action="store_true", help="Emit JSON instead of a table"
    )
    p_idea_list.add_argument(
        "--llm",
        action="store_true",
        help="Extract keywords via the head model (falls back to heuristic)",
    )
    p_idea_list.set_defaults(func=_cmd_idea_list)

    p_idea.set_defaults(func=_idea_dispatch)

    # project ------------------------------------------------------------- #
    p_project = sub.add_parser(
        "project",
        help="Load and list project notes as context objects",
        description="Load project notes into context objects (keyword-extracted).",
    )
    project_sub = p_project.add_subparsers(
        dest="project_command", metavar="<subcommand>"
    )

    p_project_list = project_sub.add_parser("list", help="List all project notes")
    _add_path_arg(p_project_list)
    p_project_list.add_argument(
        "--json", action="store_true", help="Emit JSON instead of a table"
    )
    p_project_list.add_argument(
        "--llm",
        action="store_true",
        help="Extract keywords via the head model (falls back to heuristic)",
    )
    p_project_list.set_defaults(func=_cmd_project_list)

    p_project.set_defaults(func=_project_dispatch)

    # router -------------------------------------------------------------- #
    p_router = sub.add_parser(
        "router",
        help="Plan and run routed completions (head-switching + fallback)",
        description="Inspect the routing plan or run a routed chat completion.",
    )
    router_sub = p_router.add_subparsers(dest="router_command", metavar="<subcommand>")

    p_router_plan = router_sub.add_parser(
        "plan",
        help="Show the active head, fallback chain, and per-model call kwargs",
    )
    _add_path_arg(p_router_plan)
    p_router_plan.add_argument(
        "--head",
        default=None,
        help="Override the active head (role alias or model id)",
    )
    p_router_plan.set_defaults(func=_cmd_router_plan)

    p_router_chat = router_sub.add_parser(
        "chat",
        help="Run a routed completion (requires the 'llm' extra + a backend)",
    )
    _add_path_arg(p_router_chat)
    p_router_chat.add_argument(
        "--head",
        default=None,
        help="Override the active head (role alias or model id)",
    )
    p_router_chat.add_argument(
        "-m",
        "--message",
        required=True,
        help="User message to send",
    )
    p_router_chat.add_argument(
        "--no-fallback",
        action="store_true",
        help="Only try the active head (no fallback chain)",
    )
    p_router_chat.set_defaults(func=_cmd_router_chat)

    p_router.set_defaults(func=_router_dispatch)

    return parser


def _config_dispatch(args: argparse.Namespace) -> int:
    """Fallback when `aos config` is called without a subcommand."""
    print("usage: aos config {init,show} [path]")
    return 1


def _models_dispatch(args: argparse.Namespace) -> int:
    """Fallback when `aos models` is called without a subcommand."""
    print("usage: aos models {list,import} [path]")
    return 1


def _note_dispatch(args: argparse.Namespace) -> int:
    """Fallback when `aos note` is called without a subcommand."""
    print("usage: aos note {new,validate} ...")
    return 1


def _idea_dispatch(args: argparse.Namespace) -> int:
    """Fallback when `aos idea` is called without a subcommand."""
    print("usage: aos idea list [path] [--json] [--llm]")
    return 1


def _project_dispatch(args: argparse.Namespace) -> int:
    """Fallback when `aos project` is called without a subcommand."""
    print("usage: aos project list [path] [--json] [--llm]")
    return 1


def _agent_dispatch(args: argparse.Namespace) -> int:
    """Fallback when `aos agent` is called without a subcommand."""
    print("usage: aos agent list [path] [--json]")
    return 1


def _state_dispatch(args: argparse.Namespace) -> int:
    """Fallback when `aos state` is called without a subcommand."""
    print("usage: aos state show [path]")
    return 1


def _persona_dispatch(args: argparse.Namespace) -> int:
    """Fallback when `aos persona` is called without a subcommand."""
    print("usage: aos persona {list,use,show} ...")
    return 1


def _router_dispatch(args: argparse.Namespace) -> int:
    """Fallback when `aos router` is called without a subcommand."""
    print("usage: aos router {plan,chat} [path]")
    return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 1
    return int(func(args) or 0)


if __name__ == "__main__":
    import sys

    sys.exit(main())
