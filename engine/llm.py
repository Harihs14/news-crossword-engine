"""One small wrapper for both models: the player on a local Ollama server, the creator on Claude or on Ollama.

Every call is a single message with no history, so nothing carries over from one
call to the next. Replies are forced into a JSON schema, which small models need.
The same model, prompt and seed give the same reply, so the player really is fixed.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HOST = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").replace("0.0.0.0", "127.0.0.1")
HOST = HOST if HOST.startswith("http") else "http://" + HOST


class LLMError(RuntimeError):
    pass


def _http(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(HOST + path, data=data, headers={"Content-Type": "application/json"})
    # talk to the local server directly, whatever proxy the machine has
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise LLMError(f"Ollama said {e.code}: {e.read().decode(errors='replace')[:300]}")
    except OSError as e:
        raise LLMError(f"Ollama is not reachable at {HOST}. Start it with `ollama serve`. ({e})")


def ask(model, system, prompt, schema, seed, temperature=0.4, max_tokens=700):
    """Returns the parsed reply, or None if the model failed twice to produce valid JSON."""
    if model.startswith("claude:"):
        return _ask_claude(model[7:], system, prompt, schema)
    for attempt in range(2):
        out = _http("/api/chat", {
            "model": model, "stream": False, "format": schema, "keep_alive": "20m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "options": {"seed": seed + 7919 * attempt, "temperature": temperature,
                        "num_ctx": 4096, "num_predict": max_tokens}})
        try:
            return json.loads(out["message"]["content"])
        except ValueError:
            continue
    return None


def _ask_claude(model, system, prompt, schema):
    """Claude through the Claude Code command line: a fresh process each time, no tools, no saved session."""
    exe = shutil.which("claude") or next((str(p) for p in (Path.home() / ".local/bin/claude.exe", Path.home() / ".local/bin/claude")
                                          if p.exists()), None)
    if not exe:
        raise LLMError("Claude Code is not installed. See the README.")
    cmd = [exe, "-p", "--model", model, "--effort", "low", "--system-prompt", system, "--tools", "", "--setting-sources", "",
           "--strict-mcp-config", "--no-session-persistence", "--output-format", "json", "--json-schema", json.dumps(schema)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC_BASE", "ANTHROPIC_AUTH"))}
    for attempt in range(3):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as cwd:
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", cwd=cwd, env=env, timeout=300)
        try:
            out = json.loads(r.stdout)
        except ValueError:
            out = {"is_error": True, "result": (r.stderr or r.stdout)[:300]}
        if out.get("is_error"):
            if attempt == 2 or "log" in str(out.get("result")).lower():
                raise LLMError(f"Claude Code: {out.get('result')}")
            time.sleep(10 * (attempt + 1))
            continue
        if isinstance(out.get("structured_output"), dict):
            return out["structured_output"]
        try:
            return json.loads(re.search(r"\{.*\}", out["result"], re.S).group())
        except (AttributeError, ValueError):
            continue
    return None


def fingerprint(*models):
    """Exact model builds in use, saved with every run."""
    cloud = {m: "through Claude Code" for m in models if m.startswith("claude:")}
    models = [m for m in models if m not in cloud]
    have = {m["name"]: m["digest"][:12] for m in _http("/api/tags")["models"]}
    missing = [m for m in models if m not in have]
    if missing:
        raise LLMError(f"missing Ollama model(s): {', '.join(missing)}. Run `ollama pull <name>`.")
    return {**cloud, **{m: have[m] for m in models}}


def obj(**props):
    return {"type": "object", "properties": props, "required": list(props)}


def arr(items, lo, hi):
    return {"type": "array", "items": items, "minItems": lo, "maxItems": hi}


STR = {"type": "string"}
