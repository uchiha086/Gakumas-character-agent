"""Offline illustration similarity. Only public, labeled reference features are cached."""
from __future__ import annotations

import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from backend.engine.shared.config import VisualMatchConfig

MODEL_HASH = "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"
MODEL_NAME = "clip_visual_q8.onnx"
INDEX_NAME = "gakumas_reference.npz"


def load_model(path: Path) -> Any:
    import onnxruntime as ort

    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_HASH:
        raise ValueError("Unexpected visual model checksum")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def encode(model: Any, raw: bytes) -> np.ndarray:
    with Image.open(BytesIO(raw)) as img:
        upright = ImageOps.exif_transpose(img)
        assert upright is not None
        rgb = upright.convert("RGBA")
        canvas = Image.new("RGB", rgb.size, "white")
        canvas.paste(rgb, mask=rgb.getchannel("A"))
        crop = ImageOps.fit(canvas, (224, 224), method=Image.Resampling.BICUBIC)
    pixels = np.asarray(crop, dtype=np.float32) / 255
    pixels -= np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    pixels /= np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    vector = np.asarray(model.run(["image_embeds"], {"pixel_values": pixels.transpose(2, 0, 1)[None]})[0][0])
    return np.asarray(vector / max(float(np.linalg.norm(vector)), 1e-8))


class VisualIndex:
    def __init__(self, root: Path, config: VisualMatchConfig) -> None:
        self.config = config
        self.folder = root / "data" / "models"
        self.profiles = json.loads((root / "shared_canon/visual_profiles.json").read_text(encoding="utf8"))
        with np.load(self.folder / INDEX_NAME, allow_pickle=False) as db:
            if list(db["keys"]) != [p["slug"] for p in self.profiles]:
                raise ValueError("Visual gallery needs rebuilding")
            self.vectors = db["vectors"]
        self.model: Any = None
        self.lock = Lock()

    def match(self, data_url: str) -> str:
        with self.lock:
            if self.model is None:
                self.model = load_model(self.folder / MODEL_NAME)
            vector = encode(self.model, base64.b64decode(data_url.split(",", 1)[1]))
        scores = (self.vectors @ vector).max(axis=1)
        first, second = np.argsort(scores)[-2:][::-1]
        best = float(scores[first])
        if best < self.config.min_similarity or best - scores[second] < self.config.min_margin:
            return "参考图匹配不足，勿凭配色或同学提示认人。"
        p = self.profiles[first]
        return (
            f"外观候选（非确认）：{p['name']}，标准形象为{p['hair']}、{p['feature']}，"
            f"相似度{best:.2f}。比对实际细节，有矛盾就排除，不能凭此确认身份。"
        )
