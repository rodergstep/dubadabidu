# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write the dubbing contract's JSON Schemas to contract/schemas/.

    python scripts/export_contract.py

tests/core/test_contract.py fails when the committed files and the models in
core/job.py + core/dub_api.py disagree, so run this after changing either.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dubadabidu.core import dub_api  # noqa: E402


def render(schema: dict) -> str:
    return json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def main() -> None:
    out = ROOT / "contract" / "schemas"
    out.mkdir(parents=True, exist_ok=True)
    for name, schema in dub_api.schemas().items():
        (out / f"{name}.schema.json").write_text(render(schema), encoding="utf-8")
        print(f"wrote contract/schemas/{name}.schema.json")


if __name__ == "__main__":
    main()
