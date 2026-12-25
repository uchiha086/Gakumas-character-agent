"""Config load, override and reload must reject silent misconfiguration."""

import shutil
from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.shared.config import GatesConfig, PipelineConfig
from backend.engine.shared.errors import ConfigValidationError
from backend.tests.conftest import REPO_ROOT
from pydantic import ValidationError


def test_disabled_compatibility_settings_keep_effective_config() -> None:
    base = PipelineConfig.from_raw({})
    assert not base.routing.local_embedding_escalation.enabled
    old = PipelineConfig.from_raw({
        "embeddings": {"api_fallback": {
            "enabled": False, "model": "", "base_url": "", "api_key_env": "",
        }},
        "routing": {"local_embedding_escalation": {"enabled": False},
                    "router_llm_gray_zone_only": False},
    })
    assert old.model_dump() == base.model_dump()


@pytest.mark.parametrize(("overrides", "path"), [
    ({"embeddings": {"api_fallback": {"enabled": True}}}, "embeddings.api_fallback.enabled"),
    ({"embeddings": {"api_fallback": {"enabeld": True}}}, "embeddings.api_fallback.enabeld"),
    ({"routing": {"local_embedding_escalation": {"enabled": True}}}, "routing.local_embedding_escalation.enabled"),
    ({"routing": {"router_llm_gray_zone_only": True}}, "routing.router_llm_gray_zone_only"),
    ({"group_chat": {"native_histroy_enabled": True}}, "group_chat.native_histroy_enabled"),
    ({"bad_section": {}}, "bad_section"),
])
def test_invalid_settings_rejected_in_overrides(overrides: dict, path: str) -> None:
    with pytest.raises(ConfigValidationError) as exc:
        FileSystemAssetProvider(REPO_ROOT, pipeline_overrides=overrides)
    assert path in str(exc.value)


def test_strict_keys_allow_domain_maps() -> None:
    cfg = PipelineConfig.from_raw({"understanding": {"search_aliases": {"任意键": ["别名"]}}})
    assert cfg.understanding.search_aliases == {"任意键": ["别名"]}
    with pytest.raises(ValidationError, match="unknown_rule"):
        GatesConfig.from_raw({"unknown_rule": ".*"})


@pytest.mark.parametrize("invalid", [
    "group_chat:\n  native_history_enabled: true\n  native_history_enabled: false\n",
    "group_chat:\n  native_histroy_enabled: true\n",
])
def test_invalid_reload_preserves_snapshot(tmp_path: Path, invalid: str) -> None:
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    provider = FileSystemAssetProvider(tmp_path)
    previous = provider.get_config()
    (tmp_path / "configs/pipeline.config.yaml").write_text(invalid, encoding="utf8")
    with pytest.raises(ConfigValidationError):
        provider.reload()
    assert provider.get_config() is previous


def test_distributed_yaml_must_spell_out_model_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yaml
    from scripts import validate_assets

    folder = tmp_path / "configs"
    shutil.copytree(REPO_ROOT / "configs", folder)
    monkeypatch.setattr(validate_assets, "CONFIGS_DIR", folder)
    errors: list[str] = []
    validate_assets.validate_configs(errors)
    assert not errors
    path = folder / "pipeline.config.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf8"))
    del data["sampling"]["dialogue_generator"]["enforce_json_object"]
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf8")
    validate_assets.validate_configs(errors)
    assert any("sampling.dialogue_generator.enforce_json_object" in e for e in errors)
