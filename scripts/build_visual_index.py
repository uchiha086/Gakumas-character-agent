"""Build local CLIP gallery from official profiles. Never use live chat images."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.adapters.qq_bot.visual_index import INDEX_NAME, MODEL_NAME, encode, load_model  # noqa: E402

MODEL_URL = (
    "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/"
    "6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_quantized.onnx"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="fetch missing model and official images")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supplement", action="store_true",
                      help="keep the existing base index, add approved public references and score holdouts")
    mode.add_argument("--check-supplement", action="store_true",
                      help="score existing galleries on the same development holdouts without rebuilding")
    args = parser.parse_args()
    folder = ROOT / "data/models"
    images = folder / "gakumas_reference"
    images.mkdir(parents=True, exist_ok=True)

    def read(path: Path, url: str) -> bytes:
        if args.download and not path.exists():
            response = httpx.get(url, follow_redirects=True, timeout=90)
            response.raise_for_status()
            path.write_bytes(response.content)
        return path.read_bytes()

    read(folder / MODEL_NAME, MODEL_URL)
    model = load_model(folder / MODEL_NAME)
    if args.supplement or args.check_supplement:
        from scripts.visual_gallery import build_supplement

        build_supplement(ROOT, model, download=args.download, check_only=args.check_supplement)
        return
    profiles = json.loads((ROOT / "shared_canon/visual_profiles.json").read_text(encoding="utf8"))
    keys = [p["slug"] for p in profiles]
    examples = []
    for slug in keys:
        examples.append([
            encode(model, read(images / f"{slug}_{pose}.png",
                               f"https://gakuen.idolmaster-official.jp/assets/img/idol/{slug}/{pose}.png"))
            for pose in ("default", "thumb")
        ])
    vectors = np.asarray(examples)
    np.savez_compressed(folder / INDEX_NAME, keys=keys, vectors=vectors)
    scores = vectors[:, 0] @ vectors[:, 1].T
    print("Official artwork to thumbnail, same source, top-1:",
          int((scores.argmax(axis=1) == np.arange(len(keys))).sum()), "/", len(keys))


if __name__ == "__main__":
    main()
