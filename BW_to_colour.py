"""Automatic black-and-white image colorization.

Implements inference for Zhang, Isola, and Efros, "Colorful Image
Colorization" (ECCV 2016), using their released Caffe model through OpenCV.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path
from typing import Final

import cv2
import numpy as np


MODEL_FILES: Final[dict[str, str]] = {
    "colorization_deploy_v2.prototxt": (
        "https://raw.githubusercontent.com/richzhang/colorization/"
        "caffe/colorization/models/colorization_deploy_v2.prototxt"
    ),
    "pts_in_hull.npy": (
        "https://raw.githubusercontent.com/richzhang/colorization/"
        "caffe/colorization/resources/pts_in_hull.npy"
    ),
    "colorization_release_v2.caffemodel": (
        "https://huggingface.co/Varshithdharmaj/image-clorization/resolve/main/"
        "colorization_release_v2.caffemodel"
    ),
}
MODEL_SHA256: Final[dict[str, str]] = {
    "colorization_release_v2.caffemodel": (
        "f5af1e602646328c792e1094f9876fe9cd4c09ac46fa886e5708a1abc89137b1"
    )
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_models(model_dir: str | Path = "models") -> dict[str, Path]:
    """Download the paper authors' released model artifacts if absent."""
    destination = Path(model_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    for filename, url in MODEL_FILES.items():
        target = destination / filename
        paths[filename] = target
        if target.is_file() and target.stat().st_size > 0:
            expected = MODEL_SHA256.get(filename)
            if expected is None or _sha256(target) == expected:
                continue
            raise OSError(f"Checksum mismatch for existing model file: {target}")

        partial = target.with_suffix(target.suffix + ".part")
        print(f"Downloading {filename} ...", file=sys.stderr)
        try:
            urllib.request.urlretrieve(url, partial)
            expected = MODEL_SHA256.get(filename)
            if expected is not None and _sha256(partial) != expected:
                raise OSError(f"Checksum mismatch after downloading {filename}")
            partial.replace(target)
        except Exception:
            partial.unlink(missing_ok=True)
            raise

    return paths


class Colorizer:
    """Inference wrapper for the ECCV 2016 colorization network."""

    def __init__(self, model_dir: str | Path = "models") -> None:
        model_dir = Path(model_dir)
        prototxt = model_dir / "colorization_deploy_v2.prototxt"
        weights = model_dir / "colorization_release_v2.caffemodel"
        points_file = model_dir / "pts_in_hull.npy"
        missing = [p for p in (prototxt, weights, points_file) if not p.is_file()]
        if missing:
            names = ", ".join(path.name for path in missing)
            raise FileNotFoundError(
                f"Missing model file(s): {names}. "
                f"Run `python {Path(__file__).name} --download-model`."
            )

        try:
            read_caffe = cv2.dnn.readNetFromCaffe
        except AttributeError as exc:
            raise RuntimeError(
                "OpenCV 5 removed Caffe model support. Install the compatible "
                "version with `python -m pip install -r requirements.txt`."
            ) from exc
        self.net = read_caffe(str(prototxt), str(weights))
        points = np.load(points_file)
        if points.shape != (313, 2):
            raise ValueError(
                f"Expected 313 Lab color-bin centers, got shape {points.shape}"
            )

        class8_id = self.net.getLayerId("class8_ab")
        conv8_id = self.net.getLayerId("conv8_313_rh")
        self.net.getLayer(class8_id).blobs = [
            points.transpose().reshape(2, 313, 1, 1).astype(np.float32)
        ]
        self.net.getLayer(conv8_id).blobs = [
            np.full((1, 313), 2.606, dtype=np.float32)
        ]

    def colorize(self, gray: np.ndarray) -> np.ndarray:
        """Colorize an 8-bit grayscale image and return an 8-bit BGR image."""
        if not isinstance(gray, np.ndarray):
            raise TypeError("gray must be a NumPy array")
        if gray.ndim == 3:
            if gray.shape[2] not in (3, 4):
                raise ValueError("Input must have 1, 3, or 4 channels")
            conversion = (
                cv2.COLOR_BGRA2GRAY if gray.shape[2] == 4 else cv2.COLOR_BGR2GRAY
            )
            gray = cv2.cvtColor(gray, conversion)
        if gray.ndim != 2:
            raise ValueError("Input must be a two-dimensional grayscale image")
        if gray.size == 0:
            raise ValueError("Input image is empty")
        if gray.dtype != np.uint8:
            raise TypeError("Input image must have dtype uint8")

        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
        original_l = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[:, :, 0]

        network_rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        network_l = cv2.cvtColor(network_rgb, cv2.COLOR_RGB2Lab)[:, :, 0] - 50.0
        self.net.setInput(cv2.dnn.blobFromImage(network_l))
        predicted_ab = self.net.forward()[0].transpose(1, 2, 0)
        predicted_ab = cv2.resize(
            predicted_ab,
            (gray.shape[1], gray.shape[0]),
            interpolation=cv2.INTER_CUBIC,
        )

        lab = np.concatenate((original_l[:, :, None], predicted_ab), axis=2)
        bgr = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2BGR)
        return np.clip(np.rint(bgr * 255.0), 0, 255).astype(np.uint8)


def colorize_file(
    input_path: str | Path,
    output_path: str | Path,
    model_dir: str | Path = "models",
) -> Path:
    """Read, colorize, and save one image."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    gray = cv2.imread(str(input_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read input image: {input_path}")

    result = Colorizer(model_dir).colorize(gray)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), result):
        raise OSError(f"Could not write output image: {output_path}")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Colorize a black-and-white image with Zhang et al. (ECCV 2016)."
    )
    parser.add_argument("input", nargs="?", type=Path, help="input image")
    parser.add_argument("output", nargs="?", type=Path, help="output color image")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="download the authors' pretrained model into --model-dir",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.download_model:
        download_models(args.model_dir)
        print(f"Model files are ready in {args.model_dir}")
        if args.input is None and args.output is None:
            return 0
    if args.input is None or args.output is None:
        print("Both input and output paths are required.", file=sys.stderr)
        return 2

    output = colorize_file(args.input, args.output, args.model_dir)
    print(f"Saved colorized image to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

