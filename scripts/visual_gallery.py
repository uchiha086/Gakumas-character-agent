"""Build and compare a curated supplement. No directory scans, inference on chat or new labels."""
from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import httpx
import numpy as np
import yaml
from backend.adapters.qq_bot.vision_caption import _image_to_jpeg_b64_data_url
from backend.adapters.qq_bot.visual_index import (
    MANIFEST,
    SUPPLEMENT_NAME,
    VisualIndex,
    encode,
    gallery_version,
    plush_features,
)
from backend.engine.shared.config import VisualMatchConfig


@dataclass(frozen=True)
class Sample:
    slug: str
    path: Path
    sha256: str
    kind: str
    holdout: bool = False
    image_url: str = ""

    def read(self, client: httpx.Client | None = None) -> bytes:
        fetch = bool(client and self.image_url and not self.path.exists())
        if fetch and client:
            raw = client.get(self.image_url).raise_for_status().content
        else:
            raw = self.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.sha256:
            raise ValueError(f"Unexpected content for {self.path.name}")
        if fetch:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("xb") as f:
                f.write(raw)
        return raw


def samples(root: Path, keys: set[str]) -> list[Sample]:
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf8"))
    imports = root / "data/qq_sticker_imports/gakumas_bili"
    variants = root / "data/models/gakumas_variants"
    items = []
    for row in manifest["chibi"]:
        # One split for the entire artwork, including animated counterparts and all GIF frames.
        still, motion = row["paired"]
        for number, ext, holdout in ((still, "png", False), (motion, "gif", False),
                                     (row["motion"], "gif", False), (row["holdout"], "png", True)):
            suit = manifest["suits"][ext]
            record = suit["approved"][str(int(number))]
            if not re.fullmatch(r"https://i0\.hdslb\.com/bfs/emote/[a-f0-9]+[.]" + ext, record["image"]):
                raise ValueError("Invalid official sticker reference")
            path = imports / str(int(suit["id"])) / f"{int(number)}.{ext}"
            if not path.is_file():
                path = variants / path.name  # Never write into the live sticker library.
            items.append(Sample(row["slug"], path, record["sha256"], "chibi", holdout, record["image"]))

    for row in manifest["variants"]:
        if (row["kind"] not in {"outfit", "plush"}
                or not re.fullmatch(r"[a-z0-9_-]+[.]jpg", row["file"])
                or not row["source"].startswith("https://shop.asobistore.jp/products/detail/")
                or not row["image"].startswith("https://shop.asobistore.jp/simages/product_image_large/")):
            raise ValueError("Invalid official product reference")
        items.append(Sample(row["slug"], variants / row["file"],
                            row["sha256"], row["kind"], row.get("holdout", False), row["image"]))
    if not items or any(s.slug not in keys for s in items):
        raise ValueError("Unknown or missing gallery labels")
    if len({s.sha256 for s in items}) != len(items) or len({s.path for s in items}) != len(items):
        raise ValueError("Duplicate reference or holdout leakage")
    return items


def build_supplement(root: Path, model: Any, *, download: bool, check_only: bool = False) -> None:
    raw = yaml.safe_load((root / "configs/pipeline.config.yaml").read_text(encoding="utf8"))
    config = VisualMatchConfig.model_validate(raw["visual_match"])
    base = VisualIndex(root, config, supplement=False)
    names = {p["slug"]: p["name"] for p in base.profiles}
    refs = samples(root, set(names))
    slugs, vectors, validation = [], [], []
    plush_slugs, heads, colors = [], [], []
    with httpx.Client(timeout=30, follow_redirects=False) as client:
        for sample in refs:
            if check_only and not sample.holdout:
                continue
            data = sample.read(client if download else None)
            if sample.holdout:
                jpeg = base64.b64decode(_image_to_jpeg_b64_data_url(data).split(",", 1)[1])
                local = plush_features(model, jpeg) if sample.kind == "plush" else None
                validation.append((sample, encode(model, jpeg), local))
            else:
                slugs.append(sample.slug)
                vectors.append(encode(model, data, middle_frame=sample.path.suffix == ".gif"))
                if sample.kind == "plush":
                    head, color = plush_features(model, data)
                    plush_slugs.append(sample.slug)
                    heads.append(head)
                    colors.append(color)

    target = base.folder / SUPPLEMENT_NAME
    if not check_only:
        with NamedTemporaryFile(dir=base.folder, suffix=".npz", delete=False) as tmp:
            np.savez_compressed(tmp, version=gallery_version(root), slugs=slugs, vectors=vectors,
                                plush_slugs=plush_slugs, heads=heads, colors=colors)
        Path(tmp.name).replace(target)
        print(f"Added {len(slugs)} references for {len(set(slugs))} characters to {target.name}")
    enhanced = VisualIndex(root, config)
    if enhanced.extra is None or enhanced.plush is None:
        raise ValueError("Could not reload supplement")
    print("Development holdouts, not blind. Known medium only, no names or caption hints.")
    for kind in sorted({s.kind for s, _, _ in validation}):
        runs = [("original", base), ("enhanced", enhanced)]
        if kind == "plush":
            runs.insert(1, ("whole-only", enhanced))
        for label, index in runs:
            hits, misses, rejected = [], [], []
            for s, vector, local in validation:
                if s.kind != kind:
                    continue
                answer = index.candidate(vector, local=local if label == "enhanced" else None)
                if not answer.startswith("外观候选（非确认）："):
                    rejected.append(s.slug)
                elif answer.startswith(f"外观候选（非确认）：{names[s.slug]}，"):
                    hits.append(s.slug)
                else:
                    misses.append(f"{s.slug}->{answer.split('：')[1].split('，')[0]}")
            print(f"{kind} {label}: passed={len(hits) + len(misses)} correct={len(hits)} "
                  f"wrong={len(misses)} abstained={len(rejected)} {hits=} {misses=}")
