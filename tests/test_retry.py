import pytest

import src.llm_retry as retry


class APIError(Exception):
    def __init__(self, code):
        super().__init__(f"{code} ERROR")
        self.code = code


def test_retries_transient_then_succeeds(monkeypatch):
    monkeypatch.setattr(retry.time, "sleep", lambda s: None)
    calls = []

    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise APIError(503)
        return "ok"

    assert retry.with_retry(fn) == "ok"
    assert len(calls) == 3


def test_does_not_retry_client_errors(monkeypatch):
    monkeypatch.setattr(retry.time, "sleep", lambda s: pytest.fail("slept"))
    with pytest.raises(APIError):
        retry.with_retry(lambda: (_ for _ in ()).throw(APIError(404)))


def test_gives_up_after_budget(monkeypatch):
    monkeypatch.setattr(retry.time, "sleep", lambda s: None)
    calls = []

    def fn():
        calls.append(1)
        raise APIError(429)

    with pytest.raises(APIError):
        retry.with_retry(fn)
    assert len(calls) == retry.LLM_MAX_ATTEMPTS


def test_status_read_from_message():
    assert retry._status_of(Exception("503 UNAVAILABLE")) == 503
    assert retry._status_of(Exception("boom")) is None
