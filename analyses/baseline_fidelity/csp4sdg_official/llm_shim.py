"""Route the official CSP4SDG openai<1.0 calls to an OpenAI-compatible endpoint.

Only the endpoint and model change.  Temperature and messages are whatever the
official script sends.  `thinking: disabled` is added so the run matches the
non-thinking backbone used everywhere else in the paper.  Every response is
cached on disk keyed by the full request body, so re-runs are offline.
"""

import hashlib
import json
import os
import threading
import time

import openai

ENDPOINT = os.environ.get("OPENAI_API_BASE", "https://api.deepseek.com/v1")
MODEL = os.environ.get("CABAL_MODEL", "deepseek-v4-flash")
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.environ.get("CSP_CACHE", os.path.join(HERE, "cache"))
OFFLINE = os.environ.get("CSP_OFFLINE") == "1"

os.environ.setdefault("OPENAI_API_KEY", "offline")  # official scripts refuse to import without it
openai.api_base = ENDPOINT
openai.api_key = os.environ.get("OPENAI_API_KEY", "offline")

STATS = {"calls": 0, "cache_hits": 0, "errors": 0, "aborted": False}
_LOCK = threading.Lock()
_consecutive_errors = [0]
_original_create = openai.ChatCompletion.create


class LLMRetryAbort(RuntimeError):
    # The official Mafia extractor swallows exceptions, so drivers must also check STATS["aborted"].
    def __init__(self, msg):
        STATS["aborted"] = True
        super().__init__(msg)


class _Msg(dict):
    __getattr__ = dict.__getitem__


def _wrap(content):
    return _Msg(choices=[_Msg(message=_Msg(role="assistant", content=content))])


def create(**kwargs):
    kwargs["model"] = MODEL
    kwargs.setdefault("thinking", {"type": "disabled"})
    body = json.dumps(kwargs, ensure_ascii=False, sort_keys=True)
    path = os.path.join(CACHE_DIR, hashlib.sha256(body.encode()).hexdigest() + ".json")
    if os.path.exists(path):
        with _LOCK:
            STATS["cache_hits"] += 1
        with open(path, encoding="utf-8") as f:
            return _wrap(json.load(f)["content"])
    if OFFLINE:
        raise LLMRetryAbort("offline cache miss")
    if _consecutive_errors[0] >= 12:
        raise LLMRetryAbort("persistent LLM errors; stopping calls")
    for attempt in range(4):
        try:
            with _LOCK:
                STATS["calls"] += 1
            resp = _original_create(request_timeout=180, **kwargs)
            content = resp.choices[0].message.content
            os.makedirs(CACHE_DIR, exist_ok=True)
            tmp = f"{path}.{threading.get_ident()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"content": content, "usage": resp.get("usage"),
                           "model": resp.get("model"), "request": kwargs}, f, ensure_ascii=False)
            os.replace(tmp, path)
            _consecutive_errors[0] = 0
            return _wrap(content)
        except LLMRetryAbort:
            raise
        except Exception as exc:  # transient network / 5xx / 429
            with _LOCK:
                STATS["errors"] += 1
                _consecutive_errors[0] += 1
            print(f"   [llm error {attempt + 1}] {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            if _consecutive_errors[0] >= 12:
                raise LLMRetryAbort("persistent LLM errors; stopping calls") from exc
            time.sleep(2 ** attempt * 3)
    raise RuntimeError("LLM call failed after 4 attempts")


openai.ChatCompletion.create = create
