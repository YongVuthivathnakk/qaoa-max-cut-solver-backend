"""The committed API contract (docs/openapi.json) must match what the app actually serves."""
import json

from fastapi.testclient import TestClient

from main import app
from scripts.export_openapi import OPENAPI_FILE, render


def test_openapi_file_is_up_to_date():
    # If this fails: run `python scripts/export_openapi.py`, update docs/CONTRACT.md, and tell Frontend 1.
    assert OPENAPI_FILE.read_text(encoding="utf-8") == render()


def test_served_schema_matches_the_file():
    served = TestClient(app).get("/openapi.json").json()
    assert served == json.loads(OPENAPI_FILE.read_text(encoding="utf-8"))


def test_contract_has_the_three_endpoints():
    paths = json.loads(OPENAPI_FILE.read_text(encoding="utf-8"))["paths"]
    assert set(paths) == {"/api/health", "/api/solve", "/api/noise-sweep"}
