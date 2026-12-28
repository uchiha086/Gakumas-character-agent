"""Offline rescoring must never initialize the provider or access recorded conversations."""
from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from evals import caption_c2c_images as tool
from PIL import Image


def test_cli_requires_one_mode_and_retains_live_requirements() -> None:
    args = ["--image", "1", "fake.jpg", "--output", "out.json"]
    live = ["--yes", "--character-id", "example", "--start-turn", "1", "--end-turn", "1"]
    assert tool.parse_args(args + live).yes
    assert tool.parse_args([*args, "--rescore", "input.json"]).rescore == Path("input.json")
    for invalid in (args, args + ["--yes"], args + live + ["--rescore", "input.json"]):
        with pytest.raises(SystemExit):
            tool.parse_args(invalid)


@pytest.mark.asyncio
async def test_rescore_replaces_previous_match_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = tool.load_config_yaml(tool.ROOT / "configs/pipeline.config.yaml")
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "load_config_yaml", lambda _: pipeline)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Offline mode must not call this function")

    for name in ("LocalImages", "load_dotenv_file", "QQAliasStore", "read_sample"):
        monkeypatch.setattr(tool, name, forbidden)
    for name in ("Client", "AsyncClient"):
        monkeypatch.setattr(httpx, name, forbidden)

    seen = []
    hint = "外观候选（非确认）：甲，仅供参考。"

    class Gallery:
        def __init__(self, *args: object) -> None:
            pass

        def match_with_caption(self, data_url: str, caption: str) -> str:
            assert data_url.startswith("data:image/jpeg;base64,")
            with Image.open(BytesIO(base64.b64decode(data_url.split(",")[1]))) as image:
                assert image.size == (39, 22)
            seen.append(caption)
            return hint

    monkeypatch.setattr(tool, "VisualIndex", Gallery)
    picture = tmp_path / "input.png"
    Image.new("RGB", (39, 22), "navy").save(picture)
    visual = "动漫插画，角色拿着书。\n画面文字：晚安"
    photo = "一只玩偶旁边有真人。"
    stale = "  外观候选（非确认）：乙，相似度0.82。比对实际细节。\r\n  参考图匹配不足，冲突。  "
    report = tmp_path / "captions.json"
    report.write_text(json.dumps({
        "1": {"caption": stale + visual, "status": "skipped"},
        "2": {"caption": stale + photo, "status": "skipped_photo"},
    }), encoding="utf8")
    args = ["--image", "1", str(picture), "--image", "2", str(picture)]
    for output in ("one.json", "two.json"):
        await tool.run(tool.parse_args([*args, "--rescore", str(report), "--output", output]))
        report = tmp_path / "data/reviews" / output
        rows = json.loads(report.read_text(encoding="utf8"))
        assert rows["1"] == {"caption": f"{hint} {visual}", "status": "skipped"}
        assert rows["2"] == {"caption": photo, "status": "skipped_photo"}
    assert seen == [visual, visual]
    with pytest.raises(ValueError, match="exactly"):
        tool._rescore(report, {"2": picture}, tmp_path / "missing.json")
