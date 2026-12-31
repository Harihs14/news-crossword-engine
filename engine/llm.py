"""One small wrapper around a local Ollama server. Nothing leaves the machine and nothing costs money.

Every call is a single message with no history, so nothing carries over from one
call to the next. Replies are forced into a JSON schema, which small models need.
The same model, prompt and seed give the same reply, so the player really is fixed.
"""
import json
import os
import urllib.error
import urllib.request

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
    for attempt in range(2):
        out = _http("/api/chat", {
            "model": model, "stream": False, "format": schema, "keep_alive": "20m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "options": {"seed": seed + 7919 * attempt, "temperature": temperature,
                        "num_ctx": 8192, "num_predict": max_tokens}})
        try:
            return json.loads(out["message"]["content"])
        except ValueError:
            continue
    return None


def fingerprint(*models):
    """Exact model builds in use, saved with every run."""
    have = {m["name"]: m["digest"][:12] for m in _http("/api/tags")["models"]}
    missing = [m for m in models if m not in have]
    if missing:
        raise LLMError(f"missing Ollama model(s): {', '.join(missing)}. Run `ollama pull <name>`.")
    return {m: have[m] for m in models}


def obj(**props):
    return {"type": "object", "properties": props, "required": list(props)}


def arr(items, lo, hi):
    return {"type": "array", "items": items, "minItems": lo, "maxItems": hi}


STR = {"type": "string"}
