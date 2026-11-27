"""List numbering is not an unfaithful number; the app retries a per-minute rate limit but not a per-day one."""
from eval import metrics as M
from llm import providers


def test_list_numbers_are_not_extra_numbers():
    rows = [{"driver": "Lewis Hamilton", "wins": 11}]
    ans = "1. Lewis Hamilton won 11 races.\n2. Nobody else is in the rows."
    assert M.extra_numbers(ans, rows, "who won most", "") == []
    assert M.extra_numbers("Lewis Hamilton won 12 races.", rows, "who won most", "") == ["12"]


def _fake(details):
    calls = []

    def f(model, messages, temperature, max_tokens):
        d = details[min(len(calls), len(details) - 1)]
        calls.append(d)
        return {"text": None if d else "ok", "error": providers.API_ERROR if d else None, "detail": d}
    return f, calls


def test_app_retries_per_minute_limit(monkeypatch):
    f, calls = _fake(["RateLimitError: tokens per minute (TPM)", None])
    monkeypatch.setattr(providers, "_call", f)
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    assert providers.call("m", [])["text"] == "ok" and len(calls) == 2


def test_app_does_not_retry_per_day_limit(monkeypatch):
    f, calls = _fake(["RateLimitError: Rate limit reached on tokens per day (TPD)"])
    monkeypatch.setattr(providers, "_call", f)
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    assert providers.call("m", [])["error"] == providers.API_ERROR and len(calls) == 1
