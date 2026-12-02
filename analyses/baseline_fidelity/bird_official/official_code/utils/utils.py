"""Drop-in replacement for the official BIRD utils/utils.py.

The official file sends a Llama-3.1 chat template to a local vLLM
`completions` endpoint.  Here the same message list goes to an
OpenAI-compatible `chat/completions` endpoint (model via `BIRD_MODEL`,
thinking disabled) with the same temperature and max_tokens.  Responses are
cached on disk; repeated identical requests (BIRD samples the same prompt
several times at temperature > 0) get distinct cache entries via a
per-process occurrence counter, so an offline replay in the same call order
reproduces every sample.
"""
import hashlib
import json
import os
import threading
import time
import urllib.request

URL = os.environ.get("BIRD_LLM_URL", os.environ.get("OPENAI_API_BASE", "https://api.deepseek.com/chat/completions"))
MODEL = os.environ.get("BIRD_MODEL", "deepseek-v4-flash")
CACHE_DIR = os.environ.get("BIRD_CACHE_DIR")
OFFLINE = os.environ.get("BIRD_OFFLINE") == "1"
_LOCK = threading.Lock()
_SEEN = {}
STATS = {"api_calls": 0, "cache_hits": 0, "errors": 0}


def chat(messages, temperature, max_tokens, tag=None):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "thinking": {"type": "disabled"},
            "stream": False}
    key = json.dumps(body, sort_keys=True, ensure_ascii=False)
    with _LOCK:
        if tag is None:
            tag = _SEEN.get(key, 0)
            _SEEN[key] = tag + 1
    digest = hashlib.sha256(f"{key}#sample={tag}".encode("utf-8")).hexdigest()
    path = os.path.join(CACHE_DIR, digest[:2], digest + ".json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            with _LOCK:
                STATS["cache_hits"] += 1
            return json.load(f)["content"]
    if OFFLINE:
        raise RuntimeError("offline cache miss")
    data = json.dumps(body).encode("utf-8")
    last = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(URL, data=data, method="POST", headers={
                "Content-Type": "application/json", "Authorization": "Bearer local"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            content = payload["choices"][0]["message"].get("content") or ""
            usage = payload.get("usage") or {}
            break
        except Exception as e:  # network / 429 / 5xx: back off, then give up
            last = e
            with _LOCK:
                STATS["errors"] += 1
            time.sleep(min(60, 2 ** attempt * 2))
    else:
        raise RuntimeError(f"LLM API errors persist: {last!r}")
    with _LOCK:
        STATS["api_calls"] += 1
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"content": content, "usage": usage, "sample": tag}, f, ensure_ascii=False)
    os.replace(tmp, path)
    return content


def ask_gpt(messages, use_temp=1, max_token=128, do_sample=True, model_name=None):
    # Official signature kept; model_name is ignored (uses configured MODEL).
    return chat(messages, use_temp, max_token)
