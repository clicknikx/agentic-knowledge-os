# Agentic Knowledge OS

A local-first, agentic "second brain". Phase 1 builds the brain: an Obsidian
vault with a PARA + Agent layout, a model router over local + hosted LLMs,
semantic search, and ingestion. Phase 2 adds voice, personas, and visuals.

Everything lives under a single project root and runs locally by default.

## Status

Phase 1 and Phase 2 core modules are complete (`v0.1.0`, `196` passing pytest tests).

- [x] Task 1 - Scaffold project root + full PARA+Agent directory tree (`aos init`)
- [x] Task 2 - Config + secrets + model registry (GGUF -> Ollama import helper)
- [x] Task 3 - Model Router (LiteLLM) with head-switching and fallback
- [x] Task 4 - Markdown/YAML note schema + writer (frontmatter + context_hash)
- [x] Task 5 - Idea & project loader (notes -> context objects; keyword extraction)
- [x] Task 6 - Web ingestion (URL -> clean tagged Markdown; simple + crawl4ai engines)
- [x] Task 7 - Compliant source connectors + search router (HN, GitHub, Reddit, YouTube, SERP, PH)
- [x] Task 8 - Broad tier connectors (IG/FB/LinkedIn/Quora via browser-use; off by default)
- [x] Task 9 - Embeddings + vector index (`aos index` / `aos ask`; hash + Ollama, JSON + LanceDB)
- [x] Task 10 - Whisper ingestion (`aos ingest-video`; URL/media via whisper, or subtitle files offline)
- [x] Task 11 - Evaluation engine (`aos evaluate`; similarity + heuristic/12B judgment -> ranked report)
- [x] Task 12 - Master index + notification callouts (`aos master` -> VAULT-MASTER-INDEX.md)
- [x] Task 13 - State sync + orchestration + on-demand agents (`aos run`, `aos new-agent`, `aos state`)

### Phase 2 - Voice, Personas & Visual Interface

- [x] Task 14 - Brainstorm extraction (`aos brainstorm`; ramble -> clustered, deduped idea notes)
- [x] Task 15 - Persona system (`aos persona list/use/show`, `aos chat`; JARVIS/FRIDAY/EDITH/KAREN)
- [x] Task 16 - Voice I/O (`aos speak`/`aos transcribe`/`aos voice`; Whisper STT + Kokoro/XTTS/ElevenLabs TTS)
- [x] Task 17 - Visual HUD (`aos hud`; FastAPI + WebSocket + reactive-orb frontend, per-persona colors)

## Quick start

```powershell
# From the project root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Initialize a workspace (vault + data dirs) in the current directory
aos init .

# Verify an existing workspace
aos init . --check

# Run the tests
pytest
```

## Workspace layout

`aos init` creates:

```
vault/                     Obsidian vault (PARA + Agent)
  00-Inbox/                Capture inbox
  01-Projects/             PARA: active projects
  02-Areas/                PARA: ongoing areas of responsibility
  03-Resources/            PARA: reference material
  04-Archive/              PARA: inactive items
  05-Agent/                Agent working area
    Reports/               Idea-to-intel reports
    Ideas/                 Brainstorm extraction (ramble -> deduped ideas)
    Index/                 Master index + notification callouts
    Sources/               Ingested source captures
    Prompts/               Prompt library
    Memory/                Agent memory notes
    Logs/                  Agent activity logs
    Personas/              JARVIS / FRIDAY / EDITH / KAREN
  _attachments/            Media
  _templates/              Note templates
  .obsidian/               Obsidian config
data/                      Runtime data (git-ignored)
  lancedb/                 Vector store
  models/gguf/             Local GGUF models (imported into Ollama)
  ingest/{raw,processed}/  Ingestion pipeline staging
  audio/                   Whisper input / TTS output
  cache/
config/                    Configuration (see Task 2)
logs/                      Runtime logs (git-ignored)
.aos/workspace.json        Workspace marker + metadata
```

## License

MIT — see [LICENSE](LICENSE).
