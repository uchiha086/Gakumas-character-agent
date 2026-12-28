"""Offline illustration similarity. Only public, labeled reference features are cached."""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any
from zipfile import BadZipFile

import numpy as np
from PIL import Image, ImageOps

from backend.adapters.qq_bot.visual_clues import appearance_candidate, fictional_subject
from backend.engine.shared.config import VisualMatchConfig
from backend.engine.shared.visual_text import split_caption

MODEL_HASH = "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"
MODEL_NAME = "clip_visual_q8.onnx"
INDEX_NAME = "gakumas_reference.npz"
SUPPLEMENT_NAME = "gakumas_supplement.npz"
MANIFEST = "shared_canon/visual_gallery.json"
INSUFFICIENT = "参考图匹配不足，勿凭配色或同学提示认人。"
_PLUSH = re.compile(r"玩偶|毛绒公仔|毛绒娃娃|布偶|棉花娃娃|毛绒人偶")
_UNSUITABLE = re.compile(
    r"多只|多个|一组|一对.{0,5}(?:玩偶|布偶|公仔|娃娃)|一排|若干|并排|合照|两只|两款|两个|[二三四五六七八九十2-9][只个件款]"
    r"|偏[左右]|靠[左右]|位于[左右]|[左右]侧的?玩偶|侧[脸面]|背面|遮挡|拼图|剪影|[不非未]居中|不是单只"
)


def gallery_version(root: Path) -> str:
    raw = (root / MANIFEST).read_text(encoding="utf8")
    return hashlib.sha256(("plush-v1" + MODEL_HASH + raw).encode()).hexdigest()


def load_model(path: Path) -> Any:
    import onnxruntime as ort

    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_HASH:
        raise ValueError("Unexpected visual model checksum")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def encode(model: Any, raw: bytes, *, middle_frame: bool = False) -> np.ndarray:
    with Image.open(BytesIO(raw)) as img:
        if middle_frame:
            img.seek(img.n_frames // 2)
        upright = ImageOps.exif_transpose(img)
        assert upright is not None
        rgb = upright.convert("RGBA")
        canvas = Image.new("RGB", rgb.size, "white")
        canvas.paste(rgb, mask=rgb.getchannel("A"))
    return _embed_rgb(model, canvas)


def _embed_rgb(model: Any, canvas: Image.Image) -> np.ndarray:
    crop = ImageOps.fit(canvas, (224, 224), method=Image.Resampling.BICUBIC)
    pixels = np.asarray(crop, dtype=np.float32) / 255
    pixels -= np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    pixels /= np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    vector = np.asarray(model.run(["image_embeds"], {"pixel_values": pixels.transpose(2, 0, 1)[None]})[0][0])
    return np.asarray(vector / max(float(np.linalg.norm(vector)), 1e-8))


def plush_features(model: Any, raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Relative product portrait boxes. Only used for single, fictional plush mascots."""
    with Image.open(BytesIO(raw)) as source:
        image = source.convert("RGB")
    w, h = image.size
    head = image.crop((round(0.20 * w), round(0.04 * h), round(0.80 * w), round(0.64 * h)))
    fringe = image.crop((round(0.35 * w), round(0.20 * h), round(0.65 * w), round(0.30 * h)))
    if not all((*fringe.size, *head.size)):
        raise ValueError("Empty plush feature area")
    color = np.asarray(np.median(np.asarray(fringe, dtype=np.float32), axis=(0, 1)))
    return _embed_rgb(model, head), color


def single_plush(caption: str) -> bool:
    subject = split_caption(caption).subject
    return bool(fictional_subject(caption) and _PLUSH.search(subject) and not _UNSUITABLE.search(subject)
                and re.search(r"单只|一只|一个|单个|居中|正中|画面中间|头套", subject))


class VisualIndex:
    def __init__(self, root: Path, config: VisualMatchConfig, *, supplement: bool = True) -> None:
        self.root = root
        self.config = config
        self.folder = root / "data" / "models"
        self.profiles = json.loads((root / "shared_canon/visual_profiles.json").read_text(encoding="utf8"))
        with np.load(self.folder / INDEX_NAME, allow_pickle=False) as db:
            if list(db["keys"]) != [p["slug"] for p in self.profiles]:
                raise ValueError("Visual gallery needs rebuilding")
            self.vectors = db["vectors"]
        self.extra: tuple[np.ndarray, np.ndarray] | None = None
        self.plush: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        if supplement and (self.folder / SUPPLEMENT_NAME).is_file():
            try:
                self.extra = self._load_supplement()
            except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError) as exc:
                logging.getLogger(__name__).warning("visual_supplement_invalid type=%s", type(exc).__name__)
        self.model: Any = None
        self.lock = Lock()

    def _load_supplement(self) -> tuple[np.ndarray, np.ndarray]:
        # Never require the original picture collection on a deployed bot.
        with np.load(self.folder / SUPPLEMENT_NAME, allow_pickle=False) as db:
            if db["version"].item() != gallery_version(self.root):
                raise ValueError("Stale supplement")
            keys = [p["slug"] for p in self.profiles]
            labels = np.array([keys.index(slug) for slug in db["slugs"]], dtype=np.intp)
            vectors = db["vectors"]
            if (not len(labels) or vectors.shape != (len(labels), self.vectors.shape[-1])
                    or not np.isfinite(vectors).all()
                    or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0)):
                raise ValueError("Invalid supplement")
            if "plush_slugs" in db:
                owners = np.array([keys.index(slug) for slug in db["plush_slugs"]], dtype=np.intp)
                heads, colors = db["heads"], db["colors"]
                if (len(np.unique(owners)) < 2 or heads.shape != (len(owners), vectors.shape[-1])
                        or colors.shape != (len(owners), 3) or not np.isfinite(colors).all()
                        or not np.allclose(np.linalg.norm(heads, axis=1), 1.0)):
                    raise ValueError("Invalid plush supplement")
                self.plush = owners, heads, colors
            return labels, vectors

    def _embed(self, data_url: str) -> np.ndarray:
        with self.lock:
            if self.model is None:
                self.model = load_model(self.folder / MODEL_NAME)
            return encode(self.model, base64.b64decode(data_url.split(",", 1)[1]))

    def match(self, data_url: str) -> str:
        return self.candidate(self._embed(data_url))

    def match_with_caption(self, data_url: str, caption: str) -> str:
        if not fictional_subject(caption):
            return ""
        vector = self._embed(data_url)
        local = None
        if self.plush is not None and single_plush(caption):
            try:
                with self.lock:
                    local = plush_features(self.model, base64.b64decode(data_url.split(",", 1)[1]))
            except (OSError, ValueError):
                pass  # A tiny image can still have a valid whole-image comparison.
        return self.candidate(vector, appearance_candidate(self.root, caption), local)

    def _plush_vote(self, features: tuple[np.ndarray, np.ndarray]) -> tuple[int, float, bool] | None:
        if self.plush is None:
            return None
        owners, heads, colors = self.plush
        head, color = features
        scores = np.full(len(self.profiles), -np.inf)
        np.maximum.at(scores, owners, heads @ head)
        first, second = np.argsort(scores)[-2:][::-1]
        best = float(scores[first])
        margin = best - float(scores[second])
        if best >= self.config.min_similarity and margin >= self.config.min_margin:
            return int(first), best, True
        if best >= self.config.assisted_min_similarity and margin >= self.config.assisted_min_margin:
            distances = np.linalg.norm(colors - color, axis=1)
            if set(owners[distances == distances.min()]) == {first}:
                return int(first), best, False
        return None

    def candidate(self, vector: np.ndarray, appearance: str = "",
                  local: tuple[np.ndarray, np.ndarray] | None = None) -> str:
        # Compare margins within each gallery. A whole batch of similar-looking mascot
        # photos can have high cosine scores across the board, including for other idols.
        galleries = [(self.vectors @ vector).max(axis=1)]
        if self.extra is not None:
            labels, vectors = self.extra
            if len(np.unique(labels)) >= 2:
                # Outfits of the same idol must not compete for the runner-up slot.
                scores = np.full(len(self.profiles), -np.inf)
                np.maximum.at(scores, labels, vectors @ vector)
                galleries.append(scores)
        strong: dict[int, float] = {}
        weak = set()
        for scores in galleries:
            first, second = np.argsort(scores)[-2:][::-1]
            best = float(scores[first])
            margin = best - float(scores[second])
            if best >= self.config.min_similarity and margin >= self.config.min_margin:
                strong[first] = max(strong.get(first, 0.0), best)
            elif best >= self.config.assisted_min_similarity and margin >= self.config.assisted_min_margin:
                weak.add(self.profiles[first]["name"])
        conflict = "参考图匹配不足，外观与图库排序冲突。"
        if local is not None and (vote := self._plush_vote(local)):
            owner, similarity, confident = vote
            name = self.profiles[owner]["name"]
            if (strong and owner not in strong) or (appearance and appearance != name):
                return conflict
            if confident:
                strong[owner] = max(strong.get(owner, 0.0), similarity)
            elif not strong:
                if weak and weak != {name}:
                    return conflict
                return f"外观候选（非确认）：{name}，玩偶局部弱匹配与颜色相符，不能确认身份。"
        if len(strong) > 1:
            return "参考图匹配不足，图库之间候选冲突。"
        if not strong:
            if not appearance or not weak:
                return INSUFFICIENT
            if weak != {appearance}:
                return conflict
            return f"外观候选（非确认）：{appearance}，图库弱匹配与外观特征相符，仅供参考，不能确认身份。"
        first, best = next(iter(strong.items()))
        p = self.profiles[first]
        if appearance and appearance != p["name"]:
            return conflict
        return (
            f"外观候选（非确认）：{p['name']}，标准形象为{p['hair']}、{p['feature']}，"
            f"相似度{best:.2f}。比对实际细节，有矛盾就排除，不能凭此确认身份。"
        )
