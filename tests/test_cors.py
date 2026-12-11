"""CORS tests: which web pages the browser lets call the API."""
import importlib

import pytest
from fastapi.testclient import TestClient

import main


def allowed_origin(app, origin):
    """The origin the API allows in its answer to a page at `origin`, or None if it is not allowed."""
    response = TestClient(app).get("/api/health", headers={"Origin": origin})
    return response.headers.get("access-control-allow-origin")


@pytest.mark.parametrize(
    "origin", ["http://localhost:3000", "http://localhost:3001", "http://127.0.0.1:3000", "http://localhost"]
)
def test_frontend_on_this_computer_is_allowed_on_any_port(origin):
    assert allowed_origin(main.app, origin) == origin


@pytest.mark.parametrize(
    "origin", ["https://evil.example", "http://localhost.evil.example", "http://localhost:3000.evil.example"]
)
def test_other_sites_are_not_allowed(origin):
    assert allowed_origin(main.app, origin) is None


def test_browser_preflight_for_a_solve_is_allowed():
    response = TestClient(main.app).options(
        "/api/solve",
        headers={
            "Origin": "http://localhost:3001",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3001"


def test_allowed_origins_adds_a_deployed_frontend(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://our-app.vercel.app, https://second.example")
    try:
        app = importlib.reload(main).app
        assert allowed_origin(app, "https://our-app.vercel.app") == "https://our-app.vercel.app"
        assert allowed_origin(app, "https://second.example") == "https://second.example"
        assert allowed_origin(app, "http://localhost:3000") == "http://localhost:3000"
        assert allowed_origin(app, "https://evil.example") is None
    finally:
        monkeypatch.delenv("ALLOWED_ORIGINS")
        importlib.reload(main)
