"""B7b public-symbol and JSON-schema contract baseline tests for backend.engine.shared."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from backend.engine.shared import config as cfg_mod
from backend.engine.shared import models as mod_mod
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    CharacterCard,
    CharacterState,
    TurnTrace,
    WorldCanonPack,
)


def collect_b7b_contracts() -> dict[str, Any]:
    return {
        "models_symbols": sorted(
            name for name in vars(mod_mod) if not name.startswith("_")
        ),
        "config_symbols": sorted(
            name for name in vars(cfg_mod) if not name.startswith("_")
        ),
        "schemas": {
            "RuntimeConfig": RuntimeConfig.model_json_schema(),
            "TurnTrace": TurnTrace.model_json_schema(),
            "CharacterCard": CharacterCard.model_json_schema(),
            "CharacterState": CharacterState.model_json_schema(),
            "WorldCanonPack": WorldCanonPack.model_json_schema(),
        },
    }


def test_b7b_shared_exports_and_schemas() -> None:
    data = collect_b7b_contracts()
    assert "TurnTrace" in data["models_symbols"]
    assert "CharacterCard" in data["models_symbols"]
    assert "RuntimeConfig" in data["config_symbols"]
    assert "ContextBudgetConfig" in data["config_symbols"]
    assert "GatesConfig" in data["config_symbols"]
    assert len(data["schemas"]) == 5


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    data = collect_b7b_contracts()
    out_path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    print(
        f"Wrote B7b contracts (models={len(data['models_symbols'])}, config={len(data['config_symbols'])}) to {out_path}"
    )
