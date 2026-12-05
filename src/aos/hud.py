"""Visual HUD: FastAPI + WebSocket + reactive-orb frontend (Phase 2, Task 17).

`aos hud` serves a single-page "reactive orb" UI. The orb glows in the active
persona's colour, shows a live transcript, and streams the persona's reply over
a WebSocket. It ties the whole stack together: personas (Task 15) drive the
colour/voice/model, the model router (Task 3) generates the reply, and the vault
is the brain behind it.

Layering keeps it testable:

* :func:`personas_payload`, :func:`stream_chunks`, and :func:`reply_events` are
  pure and are unit-tested with a fake router -- no server, no FastAPI.
* :func:`create_app` lazily imports FastAPI (the ``hud`` extra) and wires those
  functions into HTTP + WebSocket routes.
* :func:`run_server` lazily runs uvicorn (blocking); the CLI calls it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Optional, Union

from . import personas as personas_mod

PathLike = Union[str, Path]

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8756


# --------------------------------------------------------------------------- #
# Pure core (no FastAPI)
# --------------------------------------------------------------------------- #


def personas_payload(root: PathLike) -> list[dict]:
    """Persona metadata for the frontend (name, colour, role, active flag)."""
    return [
        {
            "name": spec.name,
            "role": spec.role,
            "tone": spec.tone,
            "color": spec.color,
            "voice": spec.voice,
            "active": active,
        }
        for spec, active in personas_mod.list_personas(root)
    ]


def stream_chunks(text: str, *, group: int = 3) -> Iterator[str]:
    """Yield ``text`` in small word groups to simulate token streaming."""
    words = text.split()
    for i in range(0, len(words), group):
        yield " ".join(words[i : i + group]) + (" " if i + group < len(words) else "")


def reply_events(
    root: PathLike,
    text: str,
    persona: Optional[str],
    router: Any,
    history: Optional[list[dict]] = None,
) -> Iterator[dict]:
    """Yield the WebSocket event stream for one user message with prior conversation history."""
    from . import loader as loader_mod

    spec = personas_mod.get_persona(root, persona)
    yield {
        "type": "persona",
        "name": spec.name,
        "color": spec.color,
        "role": spec.role,
    }

    try:
        router.set_head(spec.model)
    except (KeyError, AttributeError):
        pass

    try:
        messages = personas_mod.persona_messages(spec, text, history=history)
        result = router.complete(messages)
        reply = loader_mod._extract_text(result.response).strip()
        model = getattr(result, "model_id", "?")
    except Exception as exc:  # noqa: BLE001 - surface backend failures to the UI
        yield {"type": "error", "message": str(exc), "persona": spec.name}
        return

    for chunk in stream_chunks(reply):
        yield {"type": "chunk", "text": chunk}
    yield {"type": "done", "persona": spec.name, "model": model}


# --------------------------------------------------------------------------- #
# Frontend
# --------------------------------------------------------------------------- #

INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>STARK INDUSTRIES // Agentic Knowledge OS Control Dashboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Orbitron:wght@400;600;700;900&family=Rajdhani:wght@500;600;700&family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --theme-color: #00F0FF;
    --theme-rgb: 0, 240, 255;
    --orb: var(--theme-color);
    --bg-dark: #050811;
    --panel-bg: rgba(10, 16, 30, 0.75);
    --panel-border: rgba(0, 240, 255, 0.25);
    --glow-strength: 0 0 25px rgba(var(--theme-rgb), 0.4);
    --text-main: #E2E8F0;
    --text-muted: #64748B;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; user-select: none; }

  body {
    height: 100vh;
    width: 100vw;
    overflow: hidden;
    background: var(--bg-dark);
    color: var(--text-main);
    font-family: 'Rajdhani', 'Inter', sans-serif;
    display: flex;
    flex-direction: column;
    position: relative;
  }

  /* Background Grid & Scanline FX */
  #canvas-bg {
    position: absolute;
    top: 0; left: 0; width: 100%; height: 100%;
    z-index: 1;
    pointer-events: none;
  }

  .scanlines {
    position: absolute;
    top: 0; left: 0; width: 100%; height: 100%;
    background: linear-gradient(rgba(18, 16, 16, 0) 50%, rgba(0, 0, 0, 0.25) 50%);
    background-size: 100% 4px;
    z-index: 2;
    pointer-events: none;
    opacity: 0.6;
  }

  /* HUD Layout Containers */
  .hud-wrapper {
    position: relative;
    z-index: 10;
    display: grid;
    grid-template-rows: 64px 1fr;
    height: 100vh;
    padding: 0.85rem;
    gap: 0.85rem;
  }

  /* Top Bar Header */
  header.hud-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--panel-bg);
    border: 1px solid var(--panel-border);
    backdrop-filter: blur(16px);
    border-radius: 10px;
    padding: 0 1.25rem;
    box-shadow: var(--glow-strength);
  }

  .brand-logo {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    font-family: 'Orbitron', sans-serif;
    font-weight: 900;
    font-size: 1.05rem;
    letter-spacing: 2px;
    color: var(--theme-color);
    text-shadow: 0 0 10px rgba(var(--theme-rgb), 0.6);
  }

  .brand-badge {
    background: rgba(var(--theme-rgb), 0.15);
    border: 1px solid var(--theme-color);
    font-size: 0.65rem;
    padding: 2px 8px;
    border-radius: 4px;
    letter-spacing: 1px;
  }

  /* Header Tab Navigation */
  .nav-tabs {
    display: flex;
    gap: 0.5rem;
    background: rgba(0, 0, 0, 0.4);
    padding: 4px;
    border-radius: 8px;
    border: 1px solid rgba(255, 255, 255, 0.08);
  }

  .tab-btn {
    background: transparent;
    border: none;
    color: var(--text-muted);
    font-family: 'Orbitron', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 1px;
    padding: 0.5rem 1rem;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.3s;
    display: flex;
    align-items: center;
    gap: 0.4rem;
  }

  .tab-btn:hover {
    color: var(--text-main);
    background: rgba(255, 255, 255, 0.05);
  }

  .tab-btn.active {
    color: var(--theme-color);
    background: rgba(var(--theme-rgb), 0.18);
    border: 1px solid var(--theme-color);
    box-shadow: 0 0 12px rgba(var(--theme-rgb), 0.3);
  }

  .header-telemetry {
    display: flex;
    gap: 1.5rem;
    font-family: 'Orbitron', sans-serif;
    font-size: 0.72rem;
    color: var(--text-muted);
  }

  .telemetry-item span {
    color: var(--theme-color);
    font-weight: 700;
  }

  /* Main 3-Column Content Layout */
  .hud-main {
    display: grid;
    grid-template-columns: 280px 1fr 450px;
    gap: 0.85rem;
    height: calc(100vh - 96px);
  }

  @media (max-width: 1300px) {
    .hud-main {
      grid-template-columns: 250px 1fr 380px;
    }
  }

  /* Shared HUD Panel Glassmorphism */
  .hud-panel {
    background: var(--panel-bg);
    border: 1px solid var(--panel-border);
    backdrop-filter: blur(16px);
    border-radius: 12px;
    padding: 1.2rem;
    display: flex;
    flex-direction: column;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
    position: relative;
    overflow: hidden;
  }

  .panel-header {
    font-family: 'Orbitron', sans-serif;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    color: var(--theme-color);
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--panel-border);
    padding-bottom: 0.5rem;
  }

  /* Left Panel: Personas & Telemetry */
  .persona-list {
    display: flex;
    flex-direction: column;
    gap: 0.65rem;
    margin-bottom: 1rem;
  }

  .persona-card {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-left: 4px solid var(--p-color, var(--theme-color));
    border-radius: 8px;
    padding: 0.65rem 0.85rem;
    cursor: pointer;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
  }

  .persona-card:hover {
    background: rgba(var(--theme-rgb), 0.08);
    border-color: rgba(var(--theme-rgb), 0.4);
    transform: translateX(4px);
  }

  .persona-card.active {
    background: rgba(var(--p-rgb, var(--theme-rgb)), 0.15);
    border-color: var(--p-color, var(--theme-color));
    box-shadow: 0 0 15px rgba(var(--p-rgb, var(--theme-rgb)), 0.3);
  }

  .persona-title-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.2rem;
  }

  .persona-name {
    font-family: 'Orbitron', sans-serif;
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--text-main);
  }

  .persona-status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: var(--text-muted);
  }

  .persona-card.active .persona-status-dot {
    background: var(--p-color, var(--theme-color));
    box-shadow: 0 0 8px var(--p-color, var(--theme-color));
  }

  .persona-role {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-bottom: 0.3rem;
  }

  .persona-badge-tag {
    font-family: 'Fira Code', monospace;
    font-size: 0.65rem;
    color: var(--p-color, var(--theme-color));
    background: rgba(0, 0, 0, 0.4);
    padding: 2px 6px;
    border-radius: 4px;
  }

  /* Telemetry Stats Widget */
  .telemetry-widget {
    margin-top: auto;
    background: rgba(0, 0, 0, 0.35);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 8px;
    padding: 0.75rem;
    font-family: 'Fira Code', monospace;
    font-size: 0.72rem;
  }

  .stat-row {
    display: flex;
    justify-content: space-between;
    margin-bottom: 0.4rem;
  }

  .stat-bar {
    height: 4px;
    background: rgba(255, 255, 255, 0.1);
    border-radius: 2px;
    overflow: hidden;
  }

  .stat-fill {
    height: 100%;
    background: var(--theme-color);
    box-shadow: 0 0 8px var(--theme-color);
  }

  /* Center Panel: Arc Reactor Core */
  .center-core-panel {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    position: relative;
  }

  /* Arc Reactor Hologram Container */
  .arc-container {
    position: relative;
    width: 260px;
    height: 260px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 1.5rem;
  }

  .arc-ring-outer {
    position: absolute;
    width: 100%; height: 100%;
    border: 2px dashed rgba(var(--theme-rgb), 0.4);
    border-radius: 50%;
    animation: spinClockwise 20s linear infinite;
    box-shadow: 0 0 20px rgba(var(--theme-rgb), 0.15);
  }

  .arc-ring-mid {
    position: absolute;
    width: 82%; height: 82%;
    border: 2px solid rgba(var(--theme-rgb), 0.6);
    border-top-color: transparent;
    border-bottom-color: transparent;
    border-radius: 50%;
    animation: spinCounterClockwise 12s linear infinite;
  }

  .arc-ring-inner {
    position: absolute;
    width: 64%; height: 64%;
    border: 1px solid rgba(var(--theme-rgb), 0.8);
    border-radius: 50%;
    box-shadow: inset 0 0 15px rgba(var(--theme-rgb), 0.4);
  }

  #orb {
    width: 100px; height: 100px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 35%, #FFFFFF 0%, var(--theme-color) 45%, #000000 120%);
    box-shadow: 0 0 45px 12px var(--theme-color), inset 0 0 25px rgba(255, 255, 255, 0.8);
    animation: pulseCore 3s ease-in-out infinite;
    transition: all 0.5s ease;
    z-index: 5;
  }

  #orb.speaking {
    animation: activeSpeak 0.6s ease-in-out infinite alternate;
    box-shadow: 0 0 70px 25px var(--theme-color), inset 0 0 35px #FFFFFF;
  }

  @keyframes spinClockwise { 100% { transform: rotate(360deg); } }
  @keyframes spinCounterClockwise { 100% { transform: rotate(-360deg); } }
  @keyframes pulseCore {
    0%, 100% { transform: scale(1); filter: brightness(1); }
    50% { transform: scale(1.06); filter: brightness(1.25); }
  }
  @keyframes activeSpeak {
    0% { transform: scale(1.02); filter: brightness(1.2); }
    100% { transform: scale(1.18); filter: brightness(1.5); }
  }

  .waveform-box {
    display: flex;
    align-items: center;
    gap: 6px;
    height: 32px;
  }

  .wave-bar {
    width: 4px;
    height: 15%;
    background: var(--theme-color);
    border-radius: 2px;
    box-shadow: 0 0 8px var(--theme-color);
  }

  .speaking .wave-bar {
    animation: waveAnim 0.8s ease-in-out infinite alternate;
  }

  .wave-bar:nth-child(1) { animation-delay: 0.1s; }
  .wave-bar:nth-child(2) { animation-delay: 0.3s; }
  .wave-bar:nth-child(3) { animation-delay: 0.2s; }
  .wave-bar:nth-child(4) { animation-delay: 0.4s; }
  .wave-bar:nth-child(5) { animation-delay: 0.15s; }

  @keyframes waveAnim {
    0% { height: 15%; }
    100% { height: 95%; }
  }

  /* Right Panel: Tabbed Views Container */
  .mode-view {
    display: none;
    flex-direction: column;
    height: 100%;
  }

  .mode-view.active {
    display: flex;
  }

  #transcript {
    flex: 1;
    overflow-y: auto;
    padding-right: 0.5rem;
    display: flex;
    flex-direction: column;
    gap: 0.85rem;
  }

  #transcript::-webkit-scrollbar { width: 4px; }
  #transcript::-webkit-scrollbar-thumb { background: var(--panel-border); border-radius: 4px; }

  .msg-bubble {
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
    max-width: 90%;
    animation: fadeInMsg 0.3s ease-out;
  }

  @keyframes fadeInMsg {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
  }

  .msg-bubble.user { align-self: flex-end; }

  .msg-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-family: 'Orbitron', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
  }

  .msg-bubble.user .msg-header { flex-direction: row-reverse; color: #94A3B8; }
  .msg-bubble.assistant .msg-header { color: var(--p-color, var(--theme-color)); }

  .msg-body {
    background: rgba(15, 23, 42, 0.7);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    font-size: 0.9rem;
    line-height: 1.6;
  }

  .msg-bubble.user .msg-body {
    background: rgba(var(--theme-rgb), 0.12);
    border-color: rgba(var(--theme-rgb), 0.3);
    border-top-right-radius: 2px;
  }

  .msg-bubble.assistant .msg-body {
    border-left: 3px solid var(--p-color, var(--theme-color));
    border-top-left-radius: 2px;
  }

  .composer-box {
    margin-top: 0.85rem;
    display: flex;
    gap: 0.5rem;
  }

  .hud-input, textarea.hud-input {
    background: rgba(5, 8, 17, 0.8);
    border: 1px solid var(--panel-border);
    border-radius: 8px;
    padding: 0.8rem 1rem;
    color: #FFFFFF;
    font-family: 'Inter', sans-serif;
    font-size: 0.9rem;
    outline: none;
    transition: all 0.3s;
    width: 100%;
  }

  .hud-input:focus {
    border-color: var(--theme-color);
    box-shadow: 0 0 15px rgba(var(--theme-rgb), 0.3);
  }

  .hud-btn {
    background: rgba(var(--theme-rgb), 0.15);
    border: 1px solid var(--theme-color);
    color: var(--theme-color);
    font-family: 'Orbitron', sans-serif;
    font-weight: 700;
    font-size: 0.75rem;
    letter-spacing: 1px;
    padding: 0.6rem 1.25rem;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.3s;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.4rem;
    white-space: nowrap;
  }

  .hud-btn:hover {
    background: var(--theme-color);
    color: #050811;
    box-shadow: 0 0 20px var(--theme-color);
  }

  #mic-btn.listening {
    background: #FF2E63;
    border-color: #FF2E63;
    color: #FFFFFF;
  }

  .status-footer {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-top: 0.5rem;
    font-family: 'Fira Code', monospace;
    font-size: 0.7rem;
    color: var(--text-muted);
  }

  .status-pulse-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #00FF88;
    box-shadow: 0 0 6px #00FF88;
  }

  .status-pulse-dot.disconnected {
    background: #FF5C5C;
    box-shadow: 0 0 6px #FF5C5C;
  }

  /* Result Output Cards for Modes */
  .output-scroll {
    flex: 1;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
    margin-top: 0.85rem;
    padding-right: 0.4rem;
  }

  .output-card {
    background: rgba(15, 23, 42, 0.6);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 8px;
    padding: 0.85rem;
    font-size: 0.88rem;
  }

  .output-card h4 {
    font-family: 'Orbitron', sans-serif;
    color: var(--theme-color);
    font-size: 0.85rem;
    margin-bottom: 0.3rem;
  }

  .output-card p {
    color: var(--text-main);
    line-height: 1.5;
    margin-bottom: 0.4rem;
  }

  .output-card .path-tag {
    font-family: 'Fira Code', monospace;
    font-size: 0.68rem;
    color: var(--text-muted);
  }
</style>
</head>
<body>

<canvas id="canvas-bg"></canvas>
<div class="scanlines"></div>

<div class="hud-wrapper">
  <!-- Top Telemetry Header + Navigation Tabs -->
  <header class="hud-header">
    <div class="brand-logo">
      <span>STARK INDUSTRIES</span>
      <span class="brand-badge">NEURAL OS v1.0</span>
    </div>

    <!-- Navigation Tabs for Modes -->
    <nav class="nav-tabs">
      <button class="tab-btn active" onclick="switchMode('chat', this)">[1] CHAT CONSOLE</button>
      <button class="tab-btn" onclick="switchMode('brainstorm', this)">[2] BRAINSTORM</button>
      <button class="tab-btn" onclick="switchMode('run', this)">[3] INTEL LOOP</button>
      <button class="tab-btn" onclick="switchMode('search', this)">[4] SEARCH ENGINE</button>
      <button class="tab-btn" onclick="switchMode('vault', this)">[5] VAULT MEMORY</button>
      <button class="tab-btn" onclick="switchMode('config', this)">[6] CONFIG & GATEWAY</button>
    </nav>

    <div class="header-telemetry">
      <div class="telemetry-item">STATUS: <span id="sys-status">ONLINE</span></div>
      <div class="telemetry-item">HEAD: <span id="sys-model">gemma4-e2b</span></div>
      <div class="telemetry-item">CLOCK: <span id="sys-clock">00:00:00</span></div>
    </div>
  </header>

  <!-- Main 3-Column Interface -->
  <main class="hud-main">
    <!-- Left Column: Personas & Diagnostics -->
    <section class="hud-panel">
      <div class="panel-header">
        <span>PERSONA MODULES</span>
        <span style="font-size: 0.7rem; opacity: 0.6;">[4 ACTIVE]</span>
      </div>
      
      <div id="persona-list" class="persona-list"></div>

      <div class="telemetry-widget">
        <div class="panel-header" style="border:none; padding:0; margin-bottom:0.4rem;">SYS DIAGNOSTICS</div>
        <div class="stat-row">
          <span>VRAM ALLOC</span>
          <span style="color:var(--theme-color);">3.4 / 12.0 GB</span>
        </div>
        <div class="stat-bar"><div class="stat-fill" style="width: 28%;"></div></div>

        <div class="stat-row" style="margin-top:0.5rem;">
          <span>VAULT NOTES</span>
          <span style="color:#00FF88;" id="vault-count-label">SYNCING...</span>
        </div>
        <div class="stat-bar"><div class="stat-fill" style="width: 100%; background:#00FF88; box-shadow:0 0 8px #00FF88;"></div></div>
      </div>
    </section>

    <!-- Center Column: Arc Reactor Core -->
    <section class="hud-panel center-core-panel">
      <div class="arc-container">
        <div class="arc-ring-outer"></div>
        <div class="arc-ring-mid"></div>
        <div class="arc-ring-inner"></div>
        <div id="orb"></div>
      </div>

      <div class="waveform-box" id="waveform">
        <div class="wave-bar"></div>
        <div class="wave-bar"></div>
        <div class="wave-bar"></div>
        <div class="wave-bar"></div>
        <div class="wave-bar"></div>
      </div>

      <div style="margin-top: 1rem; font-family: 'Orbitron', sans-serif; font-size: 0.8rem; letter-spacing: 2px; color: var(--theme-color);" id="active-persona-title">
        JARVIS ACTIVE
      </div>
    </section>

    <!-- Right Column: Interactive Modes -->
    <section class="hud-panel">
      <!-- MODE 1: CHAT CONSOLE -->
      <div id="mode-chat" class="mode-view active">
        <div class="panel-header">
          <span>TACTICAL TRANSCRIPT</span>
          <span style="font-size: 0.7rem; opacity: 0.6;">LIVE STREAM</span>
        </div>

        <div id="transcript"></div>

        <div class="composer-box">
          <input class="hud-input" id="input" placeholder="Query Neural OS..." autocomplete="off" />
          <button class="hud-btn" id="mic-btn">MIC</button>
          <button class="hud-btn" id="send-btn">SEND</button>
        </div>

        <div class="status-footer">
          <div class="status-pulse-dot" id="status-dot"></div>
          <span id="status-text">INITIALIZING WEBSOCKET...</span>
        </div>
      </div>

      <!-- MODE 2: BRAINSTORM EXTRACTOR -->
      <div id="mode-brainstorm" class="mode-view">
        <div class="panel-header">
          <span>BRAINSTORM EXTRACTOR</span>
          <span style="font-size: 0.7rem; opacity: 0.6;">AUTONOMOUS DEDUP</span>
        </div>
        <p style="font-size:0.82rem; color:var(--text-muted); margin-bottom:0.75rem;">
          Paste raw ideas, meeting transcripts, or text rambles. JARVIS will cluster & dedupe distinct ideas into notes in <code style="color:var(--theme-color);">00-Inbox/</code>.
        </p>

        <textarea class="hud-input" id="bs-input" rows="4" placeholder="Type or paste stream-of-consciousness ideas..."></textarea>
        <button class="hud-btn" style="margin-top:0.6rem;" onclick="runBrainstorm()">EXTRACT & DEDUPE IDEAS</button>

        <div class="output-scroll" id="bs-output"></div>
      </div>

      <!-- MODE 3: INTEL PIPELINE (aos run) -->
      <div id="mode-run" class="mode-view">
        <div class="panel-header">
          <span>IDEA-TO-INTEL RUNNER</span>
          <span style="font-size: 0.7rem; opacity: 0.6;">AOS RUN LOOP</span>
        </div>
        <p style="font-size:0.82rem; color:var(--text-muted); margin-bottom:0.75rem;">
          Runs the 1-click end-to-end loop: Idea capture $\rightarrow$ Indexing $\rightarrow$ Research evaluation $\rightarrow$ Intel Report creation.
        </p>

        <input class="hud-input" id="run-input" placeholder="Enter idea (e.g. AI-powered customer support bot)..." />
        <button class="hud-btn" style="margin-top:0.6rem;" onclick="runIntelPipeline()">RUN FULL INTEL PIPELINE</button>

        <div class="output-scroll" id="run-output"></div>
      </div>

      <!-- MODE 4: MULTI-SOURCE SEARCH -->
      <div id="mode-search" class="mode-view">
        <div class="panel-header">
          <span>LIVE SOURCE CONNECTORS</span>
          <span style="font-size: 0.7rem; opacity: 0.6;">6 SOURCES</span>
        </div>
        <p style="font-size:0.82rem; color:var(--text-muted); margin-bottom:0.75rem;">
          Search across GitHub, Reddit, YouTube, SERP, ProductHunt, and HackerNews in real-time.
        </p>

        <input class="hud-input" id="search-input" placeholder="Search keywords or tech stack..." />
        <button class="hud-btn" style="margin-top:0.6rem;" onclick="runSourceSearch()">SEARCH ALL CONNECTORS</button>

        <div class="output-scroll" id="search-output"></div>
      </div>

      <!-- MODE 5: VAULT MEMORY -->
      <div id="mode-vault" class="mode-view">
        <div class="panel-header">
          <span>VAULT MEMORY & NOTES</span>
          <span style="font-size: 0.7rem; opacity: 0.6;">PARA INDEX</span>
        </div>
        <button class="hud-btn" style="margin-bottom:0.6rem;" onclick="loadVaultData()">REFRESH VAULT INDEX</button>
        <div class="output-scroll" id="vault-output"></div>
      </div>

      <!-- MODE 6: MODEL & GATEWAY CONFIG -->
      <div id="mode-config" class="mode-view">
        <div class="panel-header">
          <span>MODEL ROUTER & GATEWAY CONFIG</span>
          <span style="font-size: 0.7rem; opacity: 0.6;">LIVE MANAGEMENT</span>
        </div>
        <p style="font-size:0.82rem; color:var(--text-muted); margin-bottom:0.75rem;">
          Configure Orchestrator Head Models, Provider Gateways (Ollama / OmniRoute / OpenRouter / OpenAI), and STT/TTS engine settings.
        </p>

        <div style="display:flex; flex-direction:column; gap:0.8rem;">
          <div>
            <label style="font-family:'Orbitron',sans-serif; font-size:0.75rem; color:var(--theme-color); display:block; margin-bottom:0.3rem;">ACTIVE HEAD MODEL</label>
            <select class="hud-input" id="cfg-head-select">
              <option value="gemma4-uncensored:latest">gemma4-uncensored:latest (Ollama Local - 5.8 GB)</option>
              <option value="gemma-4-12b-uncensored:latest">gemma-4-12b-uncensored:latest (Ollama Local - 8.5 GB)</option>
              <option value="openrouter/tencent/hy3:free">openrouter/tencent/hy3:free (OpenRouter Free)</option>
              <option value="openrouter/meta-llama/llama-3.3-70b-instruct:free">openrouter/llama-3.3-70b:free (OpenRouter Free)</option>
              <option value="openai/gpt-4o">openai/gpt-4o (OpenAI Gateway)</option>
              <option value="omniroute/auto">omniroute/auto (OmniRoute Local Gateway)</option>
            </select>
            <div style="font-size:0.7rem; color:var(--text-muted); margin-top:0.4rem; margin-bottom:0.2rem;">OR COPY & PASTE ANY OPENROUTER / CUSTOM MODEL ID:</div>
            <input class="hud-input" id="cfg-custom-model" placeholder="e.g. meta-llama/llama-3.3-70b-instruct:free or deepseek/deepseek-r1:free" />
          </div>

          <div>
            <label style="font-family:'Orbitron',sans-serif; font-size:0.75rem; color:var(--theme-color); display:block; margin-bottom:0.3rem;">WHISPER STT MODEL SIZE</label>
            <select class="hud-input" id="cfg-whisper-select">
              <option value="large-v3" selected>large-v3 (Default High Accuracy)</option>
              <option value="large">large</option>
              <option value="medium">medium</option>
              <option value="base">base</option>
            </select>
          </div>

          <div>
            <label style="font-family:'Orbitron',sans-serif; font-size:0.75rem; color:var(--theme-color); display:block; margin-bottom:0.3rem;">OMNIROUTE / CUSTOM GATEWAY URL</label>
            <input class="hud-input" id="cfg-gateway-url" placeholder="http://localhost:20128/v1" />
          </div>

          <button class="hud-btn" style="margin-top:0.4rem;" onclick="saveConfigSettings()">SAVE & APPLY CONFIGURATION</button>
        </div>

        <div class="output-scroll" id="config-status-output"></div>
      </div>
    </section>
  </main>
</div>

<script>
function switchMode(modeName, btn) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.mode-view').forEach(vw => vw.classList.remove('active'));

  if (btn) btn.classList.add('active');
  const target = document.getElementById(`mode-${modeName}`);
  if (target) target.classList.add('active');
  if (modeName === 'config') loadConfigData();
}

async function loadConfigData() {
  try {
    const res = await fetch('/api/config');
    const data = await res.json();
    document.getElementById('sys-model').textContent = data.default_head || 'gemma4-e2b';
    const select = document.getElementById('cfg-head-select');
    if (select && data.default_head) select.value = data.default_head;
  } catch(e) {}
}

async function saveConfigSettings() {
  const selectHead = document.getElementById('cfg-head-select').value;
  const customModel = document.getElementById('cfg-custom-model').value.trim();
  let head = customModel || selectHead;

  const knownPrefixes = ['openrouter/', 'omniroute/', 'openai/', 'ollama/'];
  const hasPrefix = knownPrefixes.some(p => head.startsWith(p));
  if (!hasPrefix && head.includes('/')) {
    head = 'openrouter/' + head;
  }

  const gwUrl = document.getElementById('cfg-gateway-url').value;
  const out = document.getElementById('config-status-output');

  out.innerHTML = '<div class="output-card"><p style="color:var(--theme-color);">Applying settings to config/aos.toml...</p></div>';

  try {
    const res = await fetch('/api/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        default_head: head,
        provider: 'omniroute',
        provider_url: gwUrl
      })
    });
    const data = await res.json();
    out.innerHTML = `<div class="output-card" style="border-left: 3px solid #00FF88;"><h4 style="color:#00FF88;">SUCCESSFULLY SAVED & APPLIED</h4><p>Active Orchestrator Head Model: <strong style="color:var(--theme-color);">${head}</strong></p><p class="path-tag">Config file: ${data.config_file}</p></div>`;
    document.getElementById('sys-model').textContent = head;
  } catch(err) {
    out.innerHTML = `<div class="output-card"><p style="color:#FF5C5C;">Error saving config: ${err.message}</p></div>`;
  }
}
function hexToRgb(hex) {
  hex = hex.replace('#', '');
  if (hex.length === 3) hex = hex.split('').map(x => x + x).join('');
  const num = parseInt(hex, 16);
  return `${(num >> 16) & 255}, ${(num >> 8) & 255}, ${num & 255}`;
}

const orb = document.getElementById('orb');
const waveform = document.getElementById('waveform');
const transcript = document.getElementById('transcript');
const input = document.getElementById('input');
const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');
const sysClock = document.getElementById('sys-clock');
const activePersonaTitle = document.getElementById('active-persona-title');

let activePersona = 'JARVIS';
let personaColors = {};

setInterval(() => {
  const now = new Date();
  sysClock.textContent = now.toTimeString().split(' ')[0];
}, 1000);

function switchMode(modeName) {
  document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
  document.querySelectorAll('.mode-view').forEach(vw => vw.classList.remove('active'));

  event.currentTarget.classList.add('active');
  const target = document.getElementById(`mode-${modeName}`);
  if (target) target.classList.add('active');
}

function setPersonaTheme(color, personaName) {
  const rgb = hexToRgb(color);
  document.documentElement.style.setProperty('--theme-color', color);
  document.documentElement.style.setProperty('--theme-rgb', rgb);
  activePersonaTitle.textContent = `${personaName.toUpperCase()} ACTIVE`;
  activePersonaTitle.style.color = color;
}

function addMsg(who, cls, color) {
  const bubble = document.createElement('div');
  bubble.className = `msg-bubble ${cls || 'assistant'}`;
  const pColor = color || 'var(--theme-color)';
  bubble.style.setProperty('--p-color', pColor);

  bubble.innerHTML = `
    <div class="msg-header"><span>${who.toUpperCase()}</span></div>
    <div class="msg-body"></div>
  `;

  transcript.appendChild(bubble);
  transcript.scrollTop = transcript.scrollHeight;
  return bubble.querySelector('.msg-body');
}

async function loadPersonas() {
  try {
    const res = await fetch('/api/personas');
    const list = await res.json();
    const container = document.getElementById('persona-list');
    container.innerHTML = '';

    list.forEach(p => {
      personaColors[p.name] = p.color;
      const pRgb = hexToRgb(p.color);

      const card = document.createElement('div');
      card.className = `persona-card ${p.active ? 'active' : ''}`;
      card.style.setProperty('--p-color', p.color);
      card.style.setProperty('--p-rgb', pRgb);

      card.innerHTML = `
        <div class="persona-title-row">
          <span class="persona-name">${p.name}</span>
          <div class="persona-status-dot"></div>
        </div>
        <div class="persona-role">${p.role}</div>
        <span class="persona-badge-tag">${p.voice || 'TTS VOICE'}</span>
      `;

      if (p.active) {
        activePersona = p.name;
        setPersonaTheme(p.color, p.name);
      }

      card.onclick = () => {
        activePersona = p.name;
        setPersonaTheme(p.color, p.name);
        document.querySelectorAll('.persona-card').forEach(c => c.classList.remove('active'));
        card.classList.add('active');
      };

      container.appendChild(card);
    });
  } catch (e) {
    console.error('Failed to load personas', e);
  }
}

// Mode 2: Brainstorm API Execution
async function runBrainstorm() {
  const text = document.getElementById('bs-input').value.trim();
  const out = document.getElementById('bs-output');
  if (!text) return;

  out.innerHTML = '<div class="output-card"><p>Extracting & deduping ideas with local NLP engine...</p></div>';

  try {
    const res = await fetch('/api/brainstorm', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: text })
    });
    const data = await res.json();

    out.innerHTML = '';
    if (data.ideas && data.ideas.length > 0) {
      data.ideas.forEach((item, idx) => {
        const card = document.createElement('div');
        card.className = 'output-card';
        card.innerHTML = `
          <h4>IDEA #${idx + 1}: ${item.title}</h4>
          <p>${item.one_liner}</p>
          <div class="path-tag">Saved to: ${data.paths[idx] || '00-Inbox/'}</div>
        `;
        out.appendChild(card);
      });
    } else {
      out.innerHTML = '<div class="output-card"><p>No distinct ideas found in ramble.</p></div>';
    }
  } catch (err) {
    out.innerHTML = `<div class="output-card"><p style="color:#FF5C5C;">Error: ${err.message}</p></div>`;
  }
}

// Mode 3: Intel Pipeline (aos run) API Execution
async function runIntelPipeline() {
  const query = document.getElementById('run-input').value.trim();
  const out = document.getElementById('run-output');
  if (!query) return;

  out.innerHTML = '<div class="output-card"><p>Executing full idea-to-intel loop (Capture -> Index -> Evaluate -> Report)...</p></div>';

  try {
    const res = await fetch('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: query })
    });
    const data = await res.json();

    out.innerHTML = `
      <div class="output-card">
        <h4>INTEL REPORT GENERATED</h4>
        <p><strong>Idea:</strong> ${data.idea}</p>
        <p><strong>Candidates Evaluated:</strong> ${data.candidate_count}</p>
        <p><strong>Judge Engine:</strong> ${data.judge}</p>
        <div class="path-tag">Report: ${data.report_path || 'Saved to vault/05-Agent/Reports'}</div>
        <div style="margin-top:0.4rem; font-size:0.75rem; color:var(--text-muted);">Steps completed: ${data.steps.join(' -> ')}</div>
      </div>
    `;
  } catch (err) {
    out.innerHTML = `<div class="output-card"><p style="color:#FF5C5C;">Pipeline Error: ${err.message}</p></div>`;
  }
}

// Mode 4: Multi-Source Search API Execution
async function runSourceSearch() {
  const query = document.getElementById('search-input').value.trim();
  const out = document.getElementById('search-output');
  if (!query) return;

  out.innerHTML = '<div class="output-card"><p>Querying GitHub, Reddit, YouTube, SERP, ProductHunt & HackerNews...</p></div>';

  try {
    const res = await fetch('/api/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: query })
    });
    const data = await res.json();

    out.innerHTML = '';
    if (data.items && data.items.length > 0) {
      data.items.forEach(item => {
        const card = document.createElement('div');
        card.className = 'output-card';
        card.innerHTML = `
          <h4>[${item.source || 'WEB'}] ${item.title}</h4>
          <p>${item.snippet || item.url || ''}</p>
          <a href="${item.url}" target="_blank" style="color:var(--theme-color); font-size:0.75rem;">${item.url}</a>
        `;
        out.appendChild(card);
      });
    } else {
      out.innerHTML = '<div class="output-card"><p>No results returned across enabled sources.</p></div>';
    }
  } catch (err) {
    out.innerHTML = `<div class="output-card"><p style="color:#FF5C5C;">Search Error: ${err.message}</p></div>`;
  }
}

// Mode 5: Vault Memory Loader
async function loadVaultData() {
  const out = document.getElementById('vault-output');
  const countLabel = document.getElementById('vault-count-label');

  try {
    const res = await fetch('/api/vault');
    const data = await res.json();
    countLabel.textContent = `${data.note_count || 0} NOTES`;

    out.innerHTML = '';
    if (data.notes && data.notes.length > 0) {
      data.notes.forEach(n => {
        const card = document.createElement('div');
        card.className = 'output-card';
        card.innerHTML = `
          <h4>${n.title || n.filename}</h4>
          <p>${n.body ? n.body.substring(0, 120) + '...' : 'Markdown Note'}</p>
          <div class="path-tag">Path: ${n.filepath || n.category} | Type: ${n.type || 'note'}</div>
        `;
        out.appendChild(card);
      });
    } else {
      out.innerHTML = '<div class="output-card"><p>Vault is currently empty. Scaffolding ready.</p></div>';
    }
  } catch (err) {
    countLabel.textContent = 'ERROR';
  }
}

// WebSocket & Multi-turn Chat Memory
let ws = null;
let replyBody = null;
let chatHistory = [];
let currentStreamingReply = '';

function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws`);

  ws.onopen = () => {
    statusDot.className = 'status-pulse-dot';
    statusText.textContent = 'NEURAL LINK ESTABLISHED';
  };

  ws.onclose = () => {
    statusDot.className = 'status-pulse-dot disconnected';
    statusText.textContent = 'DISCONNECTED - RECONNECTING...';
    setTimeout(connectWS, 1500);
  };

  ws.onmessage = (e) => {
    const ev = JSON.parse(e.data);
    if (ev.type === 'persona') {
      const pColor = ev.color || personaColors[ev.name] || 'var(--theme-color)';
      setPersonaTheme(pColor, ev.name);
      replyBody = addMsg(ev.name, 'assistant', pColor);
      currentStreamingReply = '';
      orb.classList.add('speaking');
      waveform.classList.add('speaking');
    } else if (ev.type === 'chunk' && replyBody) {
      replyBody.textContent += ev.text;
      currentStreamingReply += ev.text;
      transcript.scrollTop = transcript.scrollHeight;
    } else if (ev.type === 'done') {
      orb.classList.remove('speaking');
      waveform.classList.remove('speaking');
      if (currentStreamingReply.trim()) {
        chatHistory.push({ role: 'assistant', content: currentStreamingReply.trim() });
      }
      document.getElementById('sys-model').textContent = ev.model || 'gemma4-uncensored:latest';
    } else if (ev.type === 'error') {
      orb.classList.remove('speaking');
      waveform.classList.remove('speaking');
      if (replyBody) replyBody.textContent = `[ERROR] ${ev.message}`;
    }
  };
}

async function sendQuery() {
  const text = input.value.trim();
  if (!text) return;

  addMsg('YOU', 'user', 'var(--theme-color)').textContent = text;
  input.value = '';

  chatHistory.push({ role: 'user', content: text });
  const recentHistory = chatHistory.slice(-10);

  if (ws && ws.readyState === 1) {
    ws.send(JSON.stringify({ text: text, persona: activePersona, history: recentHistory }));
  } else {
    const pColor = personaColors[activePersona] || 'var(--theme-color)';
    replyBody = addMsg(activePersona, 'assistant', pColor);
    orb.classList.add('speaking');
    waveform.classList.add('speaking');

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: text, persona: activePersona, history: recentHistory })
      });
      const data = await res.json();
      orb.classList.remove('speaking');
      waveform.classList.remove('speaking');

      if (data.error) {
        replyBody.textContent = `[ERROR] ${data.error}`;
      } else {
        replyBody.textContent = data.text;
        chatHistory.push({ role: 'assistant', content: data.text });
        if (data.model) document.getElementById('sys-model').textContent = data.model;
      }
    } catch(err) {
      orb.classList.remove('speaking');
      waveform.classList.remove('speaking');
      replyBody.textContent = `[CONNECTION ERROR] ${err.message}`;
    }
  }
}

document.getElementById('send-btn').onclick = sendQuery;
input.addEventListener('keydown', e => { if (e.key === 'Enter') sendQuery(); });

// Init Page
loadPersonas();
loadVaultData();
loadConfigData();
connectWS();
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- #
# FastAPI app + server (lazy)
# --------------------------------------------------------------------------- #


def _build_router(root: PathLike):
    from .config import AppConfig
    from .models.registry import ModelRegistry
    from .models.router import ModelRouter

    cfg = AppConfig.load(Path(root))
    registry = ModelRegistry.from_config(cfg.models_section)
    return ModelRouter(registry, config=cfg)


def create_app(root: PathLike):
    """Build the FastAPI app for the HUD (requires the ``hud`` extra)."""
    try:
        from fastapi import FastAPI, WebSocket, WebSocketDisconnect
        from fastapi.responses import HTMLResponse
    except ImportError as exc:  # pragma: no cover - exercised only w/o extra
        raise RuntimeError(
            'fastapi not installed; install with pip install -e ".[hud]"'
        ) from exc

    root = Path(root)

    class DisableWSOriginCheckMiddleware:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            if scope["type"] == "websocket":
                headers = []
                host_val = None
                for k, v in scope.get("headers", []):
                    if k.lower() == b"host":
                        host_val = v
                    if k.lower() != b"origin":
                        headers.append((k, v))
                if host_val:
                    headers.append((b"origin", b"http://" + host_val))
                scope["headers"] = headers
            await self.app(scope, receive, send)

    app = FastAPI(title="Agentic Knowledge OS HUD")
    app.add_middleware(DisableWSOriginCheckMiddleware)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML

    @app.get("/api/personas")
    def personas_api() -> list:
        return personas_payload(root)

    @app.get("/api/vault")
    def vault_api() -> dict:
        from . import loader as loader_mod
        from . import state as state_mod

        st = state_mod.load_state(root)
        notes = [n.to_dict() for n in loader_mod.load_notes(root)]
        return {
            "state": st,
            "note_count": len(notes),
            "notes": notes[:50],
        }

    @app.post("/api/brainstorm")
    async def brainstorm_api(data: dict) -> dict:
        from . import brainstorm as brainstorm_mod

        text = data.get("text", "")
        if not text.strip():
            return {"error": "No text provided"}
        ideas, paths = brainstorm_mod.brainstorm(text, root, write=True)
        return {
            "extracted_count": len(ideas),
            "ideas": [
                {
                    "title": idea.title,
                    "one_liner": idea.one_liner,
                    "sentences": idea.sentences,
                }
                for idea in ideas
            ],
            "paths": [str(p) for p in paths],
        }

    @app.post("/api/run")
    async def run_api(data: dict) -> dict:
        from . import orchestrator as orchestrator_mod
        from . import embeddings as embeddings_mod
        from . import vectorstore as vectorstore_mod
        from .config import AppConfig

        query = data.get("query", "")
        if not query.strip():
            return {"error": "No query provided"}

        cfg = AppConfig.load(Path(root))
        embedder = embeddings_mod.build_embedder(cfg)
        store = vectorstore_mod.build_vector_store(cfg, root=root)
        router = _build_router(root)

        res = orchestrator_mod.run_idea(
            root, query, embedder=embedder, store=store, router=router
        )
        return res.to_dict()

    @app.post("/api/search")
    async def search_api(data: dict) -> dict:
        from .sources import router as sources_router_mod
        from .config import AppConfig

        query = data.get("query", "")
        if not query.strip():
            return {"error": "No query provided"}

        cfg = AppConfig.load(Path(root))
        s_router = sources_router_mod.SearchRouter(cfg.sources_section)
        candidates = s_router.search(query)
        return {
            "query": query,
            "count": len(candidates),
            "items": [c.to_dict() for c in candidates],
        }

    @app.get("/api/config")
    def config_api() -> dict:
        from .config import AppConfig

        cfg = AppConfig.load(Path(root))
        return {
            "default_head": cfg.models_section.get("default_head", "gemma4-e2b"),
            "heavy_head": cfg.models_section.get("heavy_head", "gemma4-12b"),
            "mid_head": cfg.models_section.get("mid_head", "gemma4-e4b"),
            "embedding": cfg.models_section.get("embedding", "nomic-embed-text"),
            "providers": cfg.models_section.get("providers", {}),
            "registry": cfg.models_section.get("registry", []),
            "whisper_model": "large-v3",
            "tts_engine": cfg.tts_engine,
            "secrets": {
                "OPENAI_API_KEY": bool(cfg.get_secret("OPENAI_API_KEY")),
                "OPENROUTER_API_KEY": bool(cfg.get_secret("OPENROUTER_API_KEY")),
                "OMNIROUTE_API_KEY": bool(cfg.get_secret("OMNIROUTE_API_KEY")),
            },
        }

    @app.post("/api/chat")
    async def chat_api(data: dict) -> dict:
        text = data.get("text", "")
        persona_name = data.get("persona", "JARVIS")
        history = data.get("history", [])
        if not text.strip():
            return {"error": "No text provided"}

        router = _build_router(root)
        events = list(reply_events(root, text, persona_name, router, history=history))
        full_text = "".join(e.get("text", "") for e in events if e.get("type") == "chunk")
        model = next((e.get("model") for e in events if e.get("type") == "done"), "")
        error = next((e.get("message") for e in events if e.get("type") == "error"), "")

        return {
            "persona": persona_name,
            "text": full_text,
            "model": model,
            "error": error,
        }

    @app.post("/api/config")
    async def update_config_api(data: dict) -> dict:
        import re
        from .config import AppConfig

        cfg_path = Path(root) / "config" / "aos.toml"
        default_head = data.get("default_head")
        provider_name = data.get("provider")
        provider_url = data.get("provider_url")

        content = cfg_path.read_text(encoding="utf-8") if cfg_path.is_file() else ""

        if default_head:
            content = re.sub(
                r'default_head\s*=\s*"[^"]*"',
                f'default_head = "{default_head}"',
                content,
            )

        if provider_name and provider_url:
            pattern = rf'\[models\.providers\.{provider_name}\]\n(?:kind\s*=\s*"[^"]*"\n)?base_url\s*=\s*"[^"]*"'
            replacement = f'[models.providers.{provider_name}]\nkind = "openai_compatible"\nbase_url = "{provider_url}"'
            if re.search(pattern, content):
                content = re.sub(pattern, replacement, content)
            else:
                content += f'\n\n[models.providers.{provider_name}]\nkind = "openai_compatible"\nbase_url = "{provider_url}"\n'

        cfg_path.write_text(content, encoding="utf-8")
        return {"status": "updated", "config_file": str(cfg_path)}

    @app.websocket("/ws")
    async def ws_endpoint(sock: WebSocket) -> None:
        await sock.accept()
        try:
            router = _build_router(root)
        except Exception as exc:
            await sock.send_json({"type": "error", "message": f"Router Init Error: {exc}", "persona": "SYSTEM"})
            await sock.close()
            return

        try:
            while True:
                data = await sock.receive_json()
                for event in reply_events(
                    root, data.get("text", ""), data.get("persona"), router, history=data.get("history")
                ):
                    await sock.send_json(event)
        except WebSocketDisconnect:
            return
        except Exception as exc:
            await sock.send_json({"type": "error", "message": str(exc), "persona": "SYSTEM"})
            return

    return app


def run_server(
    root: PathLike, *, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT
) -> None:  # pragma: no cover - blocking server
    """Run the HUD with uvicorn (blocking). Requires the ``hud`` extra."""
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            'uvicorn not installed; install with pip install -e ".[hud]"'
        ) from exc

    try:
        from uvicorn.protocols.websockets import websockets_impl, websockets_sansio_impl
        websockets_impl.WebSocketProtocol.origins = None
        websockets_sansio_impl.WebSocketProtocol.origins = None
    except Exception:
        pass

    uvicorn.run(create_app(root), host=host, port=port, forwarded_allow_ips="*")
