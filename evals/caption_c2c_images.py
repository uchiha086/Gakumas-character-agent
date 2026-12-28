"""Caption a supplied sequence of local QQ test images. Never upload to QQ or a search tool."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

from backend.adapters.asset_loader import (
    FileSystemAssetProvider,
    load_config_yaml,
    load_dotenv_file,
)
from backend.adapters.qq_bot.session_router import QQAliasStore
from backend.adapters.qq_bot.vision_caption import VisionCaptioner, _image_to_jpeg_b64_data_url
from backend.adapters.qq_bot.visual_clues import enrich_comparison, fictional_subject
from backend.adapters.qq_bot.visual_index import VisualIndex
from backend.engine.shared.config import PipelineConfig
from backend.engine.shared.visual_text import split_caption

from evals.replay_c2c_images import ROOT, read_sample, scrub

_OLD_COMPARISON = re.compile(r"^(?:(?:外观候选（非确认）|参考图匹配不足)\S*\s*)+")


def _rescore(source: Path, files: dict[str, Path], out: Path) -> None:
    """Local pixels and cached observations only. Ignore any path embedded in a report."""
    cache = json.loads(source.read_text(encoding="utf8"))
    if not isinstance(cache, dict) or set(cache) != set(files):
        raise ValueError("Supply exactly the image turns from the caption report")
    pipeline = PipelineConfig.from_raw(load_config_yaml(ROOT / "configs/pipeline.config.yaml"))
    if not pipeline.visual_match.enabled:
        raise ValueError("Local visual matching is disabled")
    index = VisualIndex(ROOT, pipeline.visual_match)
    results = {}
    for key, path in files.items():
        row = cache[key]
        if (not isinstance(row, dict) or not isinstance(row.get("caption"), str)
                or not isinstance(row.get("status"), str) or not row["status"]):
            raise ValueError(f"Turn {key}: invalid caption report")
        visual = _OLD_COMPARISON.sub("", row["caption"].strip())
        visual = scrub(split_caption(visual).public)
        if not visual:
            raise ValueError(f"Turn {key}: no reusable caption")
        status = row["status"]
        hint = ""
        if status != "skipped_photo" and fictional_subject(visual):
            if path.stat().st_size > 20 * 1024 * 1024:
                raise ValueError("Oversized image")
            data_url = _image_to_jpeg_b64_data_url(path.read_bytes(), max_pixels=pipeline.vision_max_pixels)
            hint = enrich_comparison(ROOT, visual, index.match_with_caption(data_url, visual))
        results[key] = {"caption": (hint + " " + visual).strip(), "status": status}
        print(key, "local", hint or "no comparison", flush=True)
    with out.open("x", encoding="utf8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)


class LocalImages(VisionCaptioner):
    """Only resolve explicit CLI file arguments, never a path from the chat."""

    files: dict[str, Path]

    async def _fetch_and_encode(self, url: str) -> str:
        data = self.files[url].read_bytes()
        if len(data) > self._max_bytes:
            raise ValueError("Oversized image")
        return await asyncio.to_thread(_image_to_jpeg_b64_data_url, data, max_pixels=self._max_pixels)


async def run(args: argparse.Namespace) -> None:
    files = {key: Path(path) for key, path in args.image}
    if len(files) != len(args.image) or not all(key.isdecimal() for key in files):
        raise ValueError("Use distinct numeric image turns")
    if not all(path.is_file() for path in files.values()):
        raise ValueError("Missing test image")
    out = ROOT / "data/reviews" / args.output
    if out.resolve().parent != (ROOT / "data/reviews").resolve() or out.suffix != ".json" or out.exists():
        raise ValueError("Use a new local JSON report name")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.rescore is not None:
        if args.yes:
            raise ValueError("Cannot combine offline and paid captioning")
        await asyncio.to_thread(_rescore, args.rescore, files, out)
        return
    if not args.yes:
        raise ValueError("Live captioning requires --yes")
    from backend.adapters.qq_bot.config import load_qq_bot_config

    load_dotenv_file(ROOT)
    qq = load_qq_bot_config()
    cfg = FileSystemAssetProvider(ROOT).get_config()
    aliases = QQAliasStore(ROOT / qq.aliases_file)
    sample = read_sample(ROOT / "data/agent.db", args.character_id, args.start_turn, args.end_turn,
                         owner=lambda actor: aliases.is_owner(actor, set(qq.owner_openids)))
    if set(files) != {str(t.turn_index) for t in sample.turns if t.has_image}:
        raise ValueError("Specify exactly one --image TURN FILE per recorded image turn")
    assets = cfg.pipeline.visual_match
    index = VisualIndex(ROOT, assets) if assets.enabled else None
    cap = LocalImages(
        api_key=os.environ["DEEPSEEK_API_KEY"], model=qq.vision_model,
        base_url=os.environ.get("DEEPSEEK_BASE_URL") or cfg.pipeline.llm_provider.base_url,
        visual_root=ROOT if assets.enabled else None, visual_index=index,
        max_pixels=cfg.pipeline.vision_max_pixels, timeout_seconds=qq.vision_timeout_seconds,
        research_block_patterns=(cfg.gates.web_search_exclude, cfg.gates.web_search_sensitive,
                                 cfg.gates.web_subjective, cfg.gates.web_personal_skip),
        web_research_enabled=False,
    )
    cap.files = files
    results: dict[str, dict[str, str]] = {}
    try:
        recent = False
        for t in sample.turns:
            key = str(t.turn_index)
            question = scrub(t.user_input.partition("[图片内容识别")[0].partition("[被引用的原消息内容")[0].strip())
            if key in files:
                hint = ("[近期在辨认虚构角色]\n" if recent and not question else "") + "用户本轮说的话：" + question
                (caption, status), = await cap.describe_many_with_status([("image", key)], context_hint=hint)
                if not caption:
                    raise RuntimeError(f"Turn {key}: {status}")
                public = scrub(split_caption(caption).public)
                results[key] = {"caption": public, "status": status}
                print(key, status, public[:120], flush=True)
                out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")
            recent = bool(question and re.search(cfg.gates.image_identify, question))
    finally:
        await cap.aclose()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--yes", action="store_true",
                      help="Send these images to the configured vision model, incurring API charges.")
    mode.add_argument("--rescore", type=Path, metavar="PATH",
                      help="Use saved captions and local image files only. No network or conversation access.")
    parser.add_argument("--character-id")
    parser.add_argument("--start-turn", type=int)
    parser.add_argument("--end-turn", type=int)
    parser.add_argument("--image", nargs=2, action="append", required=True, metavar=("TURN", "FILE"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.yes and (not args.character_id or args.start_turn is None or args.end_turn is None):
        parser.error("--yes requires --character-id, --start-turn and --end-turn")
    return args


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
