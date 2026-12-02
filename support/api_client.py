"""
api_client.py — 共享 LLM 调用工具（DeepSeek 或本地 Ollama）

消除核心模块和基线中的重复 API 调用。
所有模块统一使用 call_deepseek()。

特性：
  - 支持重试降级（backup_prompts）
  - 自动处理 JSON 模式空响应（DeepSeek 已知问题）
  - finish_reason="length" 时自动翻倍 max_tokens 重试
  - HTTP 错误区分（4xx 不重试，5xx/429 指数退避）
  - 可选的 thinking 模式 + reasoning_effort 控制（reasoning_effort 为顶层参数，与 thinking 平级）

用法:
    from support.api_client import call_deepseek
    text = call_deepseek(messages, api_key)
    # 含降级链
    text = call_deepseek(messages, api_key, backup_prompts=[shorter, minimal])
"""

import json
import hashlib
import logging
import os
import time
import urllib.request
import urllib.error
import threading
from typing import Callable, List, Dict, Optional

logger = logging.getLogger("cabal.api_client")

API_URL = "https://api.deepseek.com/chat/completions"
OLLAMA_API_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_MAX_TOKENS = 512
DEFAULT_TIMEOUT = 90
DEFAULT_MAX_RETRIES = 3
MAX_API_CONCURRENCY = 500
DEFAULT_API_WORKERS = 32

# Process-wide hard limit shared by OSM, DHI, baselines and ablations.
# Every LLM HTTP request goes through call_deepseek(), so nested executors
# cannot exceed the service limit even when several experiment stages overlap.
_API_SEMAPHORE = threading.BoundedSemaphore(MAX_API_CONCURRENCY)
_USAGE_LOCAL = threading.local()
_RUNTIME_LOCK = threading.Lock()
_RUNTIME = {"cache_dir": None, "max_api_calls": None, "max_cost_cny": None,
            "provider": "deepseek", "api_url": None, "model": None,
            "offline": False, "api_calls": 0, "cache_hits": 0,
            "cost_cny": 0.0, "reserved_cost_cny": 0.0,
            "uncertain_cost_cny": 0.0}


class APIRuntimeLimitError(RuntimeError):
    pass


def configure_runtime(*, cache_dir=None, max_api_calls=None,
                      max_cost_cny=None, offline=False, reset=True,
                      provider="deepseek", api_url=None, model=None):
    """Configure process-wide request caching and hard request budgets."""
    if max_api_calls is not None and max_api_calls < 1:
        raise ValueError("max_api_calls must be positive")
    if max_cost_cny is not None and max_cost_cny <= 0:
        raise ValueError("max_cost_cny must be positive")
    if provider not in ("deepseek", "ollama"):
        raise ValueError("provider must be 'deepseek' or 'ollama'")
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    with _RUNTIME_LOCK:
        _RUNTIME.update({"cache_dir": cache_dir,
                         "max_api_calls": max_api_calls,
                         "max_cost_cny": max_cost_cny,
                         "provider": provider, "api_url": api_url,
                         "model": model,
                         "offline": bool(offline)})
        if reset:
            _RUNTIME.update({"api_calls": 0, "cache_hits": 0,
                             "cost_cny": 0.0, "reserved_cost_cny": 0.0,
                             "uncertain_cost_cny": 0.0})


def runtime_diagnostics():
    with _RUNTIME_LOCK:
        return dict(_RUNTIME)


def _cache_path(body):
    with _RUNTIME_LOCK:
        directory = _RUNTIME["cache_dir"]
    if not directory:
        return None
    digest = hashlib.sha256(json.dumps(
        body, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()
    return os.path.join(directory, f"{digest}.json")


def _read_cache(path):
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(value, dict) or not isinstance(value.get("content"), str):
        return None
    with _RUNTIME_LOCK:
        _RUNTIME["cache_hits"] += 1
    current = getattr(_USAGE_LOCAL, "current", None)
    if current is not None:
        current["cache_hits"] = current.get("cache_hits", 0) + 1
    return value


def _write_cache(path, content, usage=None, model=None):
    if not path:
        return
    temporary = f"{path}.{threading.get_ident()}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as stream:
            json.dump({"content": content, "usage": usage or {},
                       "model": model}, stream, ensure_ascii=False)
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass


def _max_request_cost_cny(body, provider):
    """Conservative upper bound used to reserve concurrent request budget.

    UTF-8 byte length upper-bounds ordinary BPE input tokens, including the
    request's structural overhead.  DeepSeek limits generated tokens by
    ``max_tokens``.  Reserving both at cache-miss/output prices is deliberately
    pessimistic; the exact server usage replaces it after a response arrives.
    """
    if provider == "ollama":
        return 0.0
    input_tokens_upper = len(json.dumps(
        body, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    output_tokens_upper = max(0, int(body.get("max_tokens", 0) or 0))
    return (input_tokens_upper * 1.0 + output_tokens_upper * 2.0) / 1_000_000


def _reserve_request(max_cost_cny=0.0):
    with _RUNTIME_LOCK:
        if _RUNTIME["offline"]:
            raise APIRuntimeLimitError("offline mode cache miss")
        if (_RUNTIME["max_api_calls"] is not None and
                _RUNTIME["api_calls"] >= _RUNTIME["max_api_calls"]):
            raise APIRuntimeLimitError("DeepSeek API call budget exhausted")
        projected = (_RUNTIME["cost_cny"]
                     + _RUNTIME["reserved_cost_cny"] + max_cost_cny)
        if (_RUNTIME["max_cost_cny"] is not None
                and projected > _RUNTIME["max_cost_cny"] + 1e-12):
            raise APIRuntimeLimitError(
                "DeepSeek API cost budget cannot reserve this request")
        _RUNTIME["api_calls"] += 1
        _RUNTIME["reserved_cost_cny"] += max_cost_cny
    return max_cost_cny


def _usage_cost_cny(usage):
    usage = usage or {}
    hit = float(usage.get("prompt_cache_hit_tokens", 0) or 0)
    miss = float(usage.get("prompt_cache_miss_tokens", 0) or 0)
    prompt = float(usage.get("prompt_tokens", hit + miss) or 0)
    output = float(usage.get("completion_tokens", 0) or 0)
    return (hit * .02 + (miss + max(0, prompt - hit - miss)) * 1.0
            + output * 2.0) / 1_000_000


def _settle_runtime_cost(reserved, usage=None, *, uncertain=False):
    with _RUNTIME_LOCK:
        _RUNTIME["reserved_cost_cny"] = max(
            0.0, _RUNTIME["reserved_cost_cny"] - reserved)
        if _RUNTIME["provider"] == "ollama":
            return
        cost = reserved if uncertain else _usage_cost_cny(usage)
        # The reservation is an upper bound.  Keep accounting truthful if a
        # provider ever reports otherwise, while making the anomaly visible.
        if cost > reserved + 1e-12:
            logger.error("server cost %.9f exceeded reservation %.9f",
                         cost, reserved)
        _RUNTIME["cost_cny"] += cost
        if uncertain:
            _RUNTIME["uncertain_cost_cny"] += cost


def begin_usage_scope():
    """Start isolated accounting for API requests made by this thread."""
    _USAGE_LOCAL.current = {"api_calls": 0, "responses": 0}


def end_usage_scope() -> dict:
    usage = dict(getattr(_USAGE_LOCAL, "current", {}) or {})
    _USAGE_LOCAL.current = None
    return usage


def _track_request():
    current = getattr(_USAGE_LOCAL, "current", None)
    if current is not None:
        current["api_calls"] += 1


def _track_usage(usage):
    current = getattr(_USAGE_LOCAL, "current", None)
    if current is None:
        return
    current["responses"] += 1
    for key, value in (usage or {}).items():
        if isinstance(value, (int, float)):
            current[key] = current.get(key, 0) + value


def call_deepseek(
    messages: List[Dict[str, str]],
    api_key: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 1.0,
    json_mode: bool = False,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    model: str = DEFAULT_MODEL,
    backup_prompts: Optional[List[str]] = None,
    user_id: str = "",
    thinking_enabled: bool = False,
    reasoning_effort: Optional[str] = None,
    usage_callback: Optional[Callable[[dict], None]] = None,
) -> Optional[str]:
    """调用 DeepSeek Chat Completions API，返回响应文本。

    Args:
        messages: [{"role": "system"|"user"|"assistant", "content": str}, ...]
        api_key: DeepSeek API key
        max_tokens: 最大输出 token 数（截断时自动翻倍重试）
        temperature: 采样温度（默认 1.0；thinking 启用时无效）
        json_mode: JSON 模式（response_format={"type": "json_object"}）
        timeout: 请求超时秒数
        max_retries: 最大重试次数
        model: 模型名称
        backup_prompts: 降级 prompt 列表，每次重试用 backup_prompts[attempt]
                        替换最后一条 user message 的 content
        user_id: 可选 user_id，用于 KVCache 隔离（max 512 chars, [a-zA-Z0-9_-]）
        thinking_enabled: 是否启用思考模式（默认关闭）
        reasoning_effort: 思考强度，"high" 或 "max"（仅 thinking_enabled=True 时生效，
                         顶层参数，与 thinking 平级，非 thinking 子字段）

    Returns:
        LLM 输出文本，或 None（全部重试失败）
    """
    with _RUNTIME_LOCK:
        provider = _RUNTIME["provider"]
        api_url = _RUNTIME["api_url"] or (
            OLLAMA_API_URL if provider == "ollama" else API_URL)
        configured_model = _RUNTIME["model"]
    model = configured_model or model
    headers = {"Content-Type": "application/json"}
    if provider == "deepseek":
        headers["Authorization"] = f"Bearer {api_key}"
    primary_cache_path = None

    for attempt in range(max_retries):
        # ── 构建当前 attempt 的 messages（可能用降级 prompt）──
        current_messages = messages
        if backup_prompts and attempt > 0 and attempt - 1 < len(backup_prompts):
            backup = backup_prompts[attempt - 1]
            current_messages = list(messages)
            last_user = next((index for index in range(len(messages) - 1, -1, -1)
                              if messages[index]["role"] == "user"), None)
            if last_user is not None:
                current_messages[last_user] = {
                    **messages[last_user], "content": backup}

        # ── 构建请求体 ──
        if provider == "ollama":
            body = {
                "model": model, "messages": current_messages,
                "stream": False, "think": bool(thinking_enabled),
                "keep_alive": "10m",
                "options": {"num_predict": max_tokens,
                            "num_ctx": int(os.environ.get(
                                "OLLAMA_NUM_CTX", "8192"))},
            }
            if not thinking_enabled:
                body["options"]["temperature"] = temperature
            if json_mode:
                body["format"] = "json"
        else:
            body = {
                "model": model,
                "messages": current_messages,
                "stream": False,
                "max_tokens": max_tokens,
            }

        # 思考模式
        if provider == "deepseek" and thinking_enabled:
            body["thinking"] = {"type": "enabled"}
            if reasoning_effort in ("high", "max"):
                body["reasoning_effort"] = reasoning_effort
            # temperature / top_p 在思考模式下无效，省略
        elif provider == "deepseek":
            body["thinking"] = {"type": "disabled"}
            body["temperature"] = temperature

        # JSON 模式
        if provider == "deepseek" and json_mode:
            body["response_format"] = {"type": "json_object"}

        # 思考 + JSON 同时启用警告（思维链可能干扰 JSON 解析）
        if thinking_enabled and json_mode:
            logger.warning(
                "Thinking mode + JSON mode enabled together — "
                "reasoning tokens may interfere with JSON parsing"
            )

        # KVCache 隔离
        if provider == "deepseek" and user_id:
            body["user_id"] = user_id

        cache_path = _cache_path(body)
        if primary_cache_path is None:
            primary_cache_path = cache_path
        cached = _read_cache(cache_path)
        if cached is not None:
            if primary_cache_path != cache_path:
                _write_cache(primary_cache_path, cached["content"],
                             cached.get("usage"), cached.get("model") or model)
            usage = cached.get("usage") or {}
            _track_usage(usage)
            if usage_callback is not None:
                usage_callback({**usage, "event": "response",
                                "model": cached.get("model") or model,
                                "finish_reason": "cache_hit",
                                "cache_hit": True})
            return cached["content"]
        data = json.dumps(body).encode("utf-8")

        # ── 发送请求 ──
        reservation = 0.0
        try:
            req = urllib.request.Request(
                api_url, data=data, headers=headers, method="POST"
            )
            reservation = _reserve_request(
                _max_request_cost_cny(body, provider))
            _track_request()
            if usage_callback is not None:
                usage_callback({"event": "request", "api_calls": 1,
                                "model": model})
            with _API_SEMAPHORE:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))

            if provider == "ollama":
                message = payload.get("message") or {}
                content = message.get("content")
                finish_reason = payload.get("done_reason", "stop")
                prompt_tokens = payload.get("prompt_eval_count", 0) or 0
                completion_tokens = payload.get("eval_count", 0) or 0
                usage = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "total_duration_ns": payload.get("total_duration", 0) or 0,
                    "load_duration_ns": payload.get("load_duration", 0) or 0,
                    "local_inference": 1,
                }
            else:
                choice = payload.get("choices", [{}])[0]
                message = choice.get("message", {})
                content = message.get("content")
                finish_reason = choice.get("finish_reason", "stop")
                usage = payload.get("usage") or {}
            _track_usage(usage)
            _settle_runtime_cost(reservation, usage)
            reservation = 0.0
            if usage_callback is not None:
                usage_callback({
                    **usage,
                    "event": "response",
                    "model": payload.get("model", model),
                    "finish_reason": finish_reason,
                })

            # 空 content（DeepSeek JSON 模式已知问题）→ 重试
            if not content:
                logger.warning(
                    "Empty content from API (finish_reason=%s), attempt=%d/%d",
                    finish_reason, attempt + 1, max_retries,
                )
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                return None

            # 截断（max_tokens 不足）→ 翻倍重试
            if finish_reason == "length":
                logger.warning(
                    "Response truncated at max_tokens=%d, doubling and retrying "
                    "(attempt=%d/%d)",
                    max_tokens, attempt + 1, max_retries,
                )
                if attempt < max_retries - 1:
                    max_tokens *= 2
                    time.sleep(2 ** attempt)
                    continue
                # 已到最大重试，返回截断内容（至少 caller 能尝试解析）
                _write_cache(cache_path, content, usage,
                             payload.get("model", model))
                if primary_cache_path != cache_path:
                    _write_cache(primary_cache_path, content, usage,
                                 payload.get("model", model))
                return content

            _write_cache(cache_path, content, usage,
                         payload.get("model", model))
            if primary_cache_path != cache_path:
                _write_cache(primary_cache_path, content, usage,
                             payload.get("model", model))
            return content

        # ── 错误处理 ──
        except urllib.error.HTTPError as e:
            if reservation:
                # A structured HTTP rejection has no completion usage.
                _settle_runtime_cost(reservation, {})
                reservation = 0.0
            # 429（限流）或 5xx（服务端错误）→ 重试
            if e.code == 429 or e.code >= 500:
                logger.warning(
                    "HTTP %d on attempt %d/%d", e.code, attempt + 1, max_retries
                )
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
            else:
                # 4xx 为客户端错误，重试无意义
                logger.error("HTTP %d: %s — not retrying", e.code, e.reason)
            return None

        except APIRuntimeLimitError:
            raise
        except Exception as e:
            if reservation:
                # The server may have completed a request before the network
                # failed.  Charge the conservative reservation so later
                # concurrent calls still cannot breach the user's hard cap.
                _settle_runtime_cost(reservation, uncertain=True)
                reservation = 0.0
            logger.warning(
                "Attempt %d/%d failed: %s", attempt + 1, max_retries, e
            )
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            return None

    return None
