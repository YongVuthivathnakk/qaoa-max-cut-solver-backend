"""Write the API contract (OpenAPI schema) to docs/openapi.json.

Run after any change to models/ or the endpoints in main.py:
    python scripts/export_openapi.py
The frontend generates its TypeScript types from this file. tests/test_contract.py fails if it is out of date.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from main import app  # noqa: E402  (needs the repo root on the path first)

OPENAPI_FILE = ROOT / "docs" / "openapi.json"


def render() -> str:
    return json.dumps(app.openapi(), indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    OPENAPI_FILE.write_text(render(), encoding="utf-8")
    print(f"Wrote {OPENAPI_FILE.relative_to(ROOT)}")
