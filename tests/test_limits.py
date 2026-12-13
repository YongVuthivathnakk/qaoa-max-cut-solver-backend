"""Tests for the request limits (limits.py): the busy limit (503) and the time limit (504)."""
import importlib

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import limits as limits_module


class FakeClock:
    """Stands in for the time module inside limits.py, so tests never wait."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def limits(monkeypatch):
    """limits.py reloaded with known settings (2 slots, 60 s), then reloaded again with the real settings."""
    monkeypatch.delenv("MAX_CONCURRENT_SOLVES", raising=False)
    monkeypatch.delenv("REQUEST_TIME_LIMIT_SECONDS", raising=False)
    yield importlib.reload(limits_module)
    monkeypatch.undo()
    importlib.reload(limits_module)


@pytest.fixture
def clock(limits, monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(limits, "time", fake)
    return fake


def make_app(limits) -> FastAPI:
    """A tiny API that uses solve_slot the way the real /api/solve does."""
    app = FastAPI()

    @app.post("/solve")
    def solve(checks: int = 1):
        with limits.solve_slot() as deadline:
            for _ in range(checks):
                deadline.check()
            return {"status": "solved"}

    return app


# ── Settings from environment variables ──────────────────────────────────────

def test_defaults_are_60_seconds_and_2_slots(limits):
    assert limits.TIME_LIMIT_SECONDS == 60
    assert limits.MAX_CONCURRENT_SOLVES == 2


def test_settings_are_read_from_environment_variables(limits, monkeypatch):
    monkeypatch.setenv("REQUEST_TIME_LIMIT_SECONDS", "30")
    monkeypatch.setenv("MAX_CONCURRENT_SOLVES", "3")
    reloaded = importlib.reload(limits)
    assert reloaded.TIME_LIMIT_SECONDS == 30
    assert reloaded.MAX_CONCURRENT_SOLVES == 3


# ── Deadline ─────────────────────────────────────────────────────────────────

def test_deadline_passes_before_the_time_is_up(limits, clock):
    deadline = limits.Deadline(10)
    clock.now += 9.9
    deadline.check()  # no error


def test_deadline_raises_once_the_time_is_up(limits, clock):
    deadline = limits.Deadline(10)
    clock.now += 10.1
    with pytest.raises(limits.TimeLimitExceeded):
        deadline.check()


# ── solve_slot: busy limit (503) ─────────────────────────────────────────────

def test_solve_slot_gives_a_deadline_with_the_time_limit(limits, clock):
    with limits.solve_slot() as deadline:
        clock.now += limits.TIME_LIMIT_SECONDS - 1
        deadline.check()
        clock.now += 2
        with pytest.raises(limits.TimeLimitExceeded):
            deadline.check()


def test_every_slot_can_be_used_at_once(limits):
    with limits.solve_slot(), limits.solve_slot():
        pass  # 2 solves at the same time is fine


def test_one_solve_too_many_gets_503_with_retry_after(limits):
    with limits.solve_slot(), limits.solve_slot():
        with pytest.raises(HTTPException) as error:
            with limits.solve_slot():
                pass
    assert error.value.status_code == 503
    assert error.value.headers == {"Retry-After": "5"}
    assert "busy" in error.value.detail


def test_slot_count_follows_the_environment_variable(limits, monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_SOLVES", "1")
    one_slot = importlib.reload(limits)
    with one_slot.solve_slot():
        with pytest.raises(HTTPException) as error:
            with one_slot.solve_slot():
                pass
    assert error.value.status_code == 503


# ── solve_slot: time limit (504) and freeing the slot ────────────────────────

def test_time_limit_turns_into_504(limits, clock):
    with pytest.raises(HTTPException) as error:
        with limits.solve_slot() as deadline:
            clock.now += limits.TIME_LIMIT_SECONDS + 1
            deadline.check()
    assert error.value.status_code == 504
    assert "60 s time limit" in error.value.detail


@pytest.mark.parametrize("ending", ["normal", "time limit", "other error"])
def test_slot_is_freed_however_the_solve_ends(limits, clock, ending):
    for _ in range(3):  # more solves than slots: works only if each one frees its slot
        try:
            with limits.solve_slot() as deadline:
                if ending == "time limit":
                    clock.now += limits.TIME_LIMIT_SECONDS + 1
                    deadline.check()
                elif ending == "other error":
                    raise ValueError("solver bug")
        except (HTTPException, ValueError):
            pass
    with limits.solve_slot(), limits.solve_slot():
        pass  # both slots are free again


def test_other_errors_pass_through_unchanged(limits):
    with pytest.raises(ValueError, match="solver bug"):
        with limits.solve_slot():
            raise ValueError("solver bug")


# ── Through a FastAPI endpoint ───────────────────────────────────────────────

def test_endpoint_answers_200_when_a_slot_is_free(limits):
    response = TestClient(make_app(limits)).post("/solve")
    assert response.status_code == 200
    assert response.json() == {"status": "solved"}


def test_endpoint_answers_503_when_every_slot_is_busy(limits):
    client = TestClient(make_app(limits))
    with limits.solve_slot(), limits.solve_slot():
        response = client.post("/solve")
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    assert client.post("/solve").status_code == 200  # free again afterwards


def test_endpoint_answers_504_when_the_time_limit_passes(limits, monkeypatch):
    monkeypatch.setattr(limits, "TIME_LIMIT_SECONDS", -1.0)  # already over the limit
    response = TestClient(make_app(limits)).post("/solve")
    assert response.status_code == 504
    assert "time limit" in response.json()["detail"]
