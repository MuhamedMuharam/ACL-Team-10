"""LLM calls through Groq's OpenAI-compatible API (free tier).

Key: environment variable GROQ_API_KEY, or a line GROQ_API_KEY=... in the git-ignored llm_config.txt at the
repo root. Models: llm_config.txt may also hold MODELS=id1,id2,id3; otherwise DEFAULT_MODELS.

call(model, messages) -> {"text", "model", "latency_ms", "input_tokens", "output_tokens", "error"}
On any failure "error" is "API connection error" and "text" is None (the caller shows the direct reading).
"""
import os
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(REPO, "llm_config.txt")
BASE_URL = "https://api.groq.com/openai/v1"
# Chat models on the Groq free tier for this key (checked with client.models.list(), 2026-11-25):
# three families (SDAIA ALLaM, Alibaba Qwen, OpenAI gpt-oss) and sizes from 7B to 120B.
DEFAULT_MODELS = ["allam-2-7b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
API_ERROR = "API connection error"


def _config():
    cfg = {}
    if os.path.exists(CONFIG):
        for line in open(CONFIG, encoding="utf-8"):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                cfg[k.strip()] = v.strip()
    return cfg


def api_key():
    return os.environ.get("GROQ_API_KEY") or _config().get("GROQ_API_KEY")


def models():
    m = os.environ.get("LLM_MODELS") or _config().get("MODELS")
    return [x.strip() for x in m.split(",")] if m else list(DEFAULT_MODELS)


_client = None


def client():
    global _client
    if _client is None:
        from openai import OpenAI
        key = api_key()
        if not key:
            return None
        _client = OpenAI(api_key=key, base_url=BASE_URL, timeout=60, max_retries=0)
    return _client


APP_RETRIES = 2          # the app waits 3 s, then 6 s on a per-minute limit before showing "API connection error"


def call(model, messages, temperature=0.0, max_tokens=700, rate_limit_retries=APP_RETRIES, wait_s=3):
    """Wait and retry on HTTP 429 (rate limit). The evaluation scripts pass more retries and a longer wait;
    latency is measured on the successful attempt only. A per-day limit is not retried: it will not free up
    in seconds, so the app shows "API connection error" and the direct reading at once."""
    for attempt in range(rate_limit_retries + 1):
        r = _call(model, messages, temperature, max_tokens)
        detail = r.get("detail") or ""
        if (r["error"] and "RateLimit" in detail and "per day" not in detail.lower()
                and attempt < rate_limit_retries):
            time.sleep(min(60, wait_s * (attempt + 1)))
            continue
        return r


def _call(model, messages, temperature, max_tokens):
    t0 = time.perf_counter()
    c = client()
    if c is None:
        return {"text": None, "model": model, "latency_ms": None, "input_tokens": None, "output_tokens": None,
                "error": API_ERROR, "detail": "no GROQ_API_KEY"}
    try:
        kw = {}
        if model.startswith("qwen/qwen3"):
            kw["extra_body"] = {"reasoning_effort": "none"}          # answer directly, no visible <think> block
        if model.startswith("openai/gpt-oss"):
            kw["extra_body"] = {"reasoning_effort": "low"}
        r = c.chat.completions.create(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, **kw)
        text = (r.choices[0].message.content or "").strip()
        if "</think>" in text:
            text = text.split("</think>")[-1].strip()
        return {"text": text, "model": model, "latency_ms": round((time.perf_counter() - t0) * 1000),
                "input_tokens": r.usage.prompt_tokens if r.usage else None,
                "output_tokens": r.usage.completion_tokens if r.usage else None, "error": None}
    except Exception as e:                                    # network, auth, rate limit, unknown model ...
        return {"text": None, "model": model, "latency_ms": round((time.perf_counter() - t0) * 1000),
                "input_tokens": None, "output_tokens": None, "error": API_ERROR, "detail": f"{type(e).__name__}: {e}"[:300]}
