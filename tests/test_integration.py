from pathlib import Path

import cv2
import numpy as np
import pytest

from BW_to_colour import Colorizer


MODEL_DIR = Path("models")
INPUT_IMAGE = Path("examples/basketball_bw.png")
HAS_ARTIFACTS = (
    (MODEL_DIR / "colorization_release_v2.caffemodel").is_file()
    and (MODEL_DIR / "colorization_deploy_v2.prototxt").is_file()
    and (MODEL_DIR / "pts_in_hull.npy").is_file()
    and INPUT_IMAGE.is_file()
)


@pytest.mark.skipif(not HAS_ARTIFACTS, reason="model/sample artifacts not downloaded")
def test_real_model_colorizes_sample():
    gray = cv2.imread(str(INPUT_IMAGE), cv2.IMREAD_GRAYSCALE)
    result = Colorizer(MODEL_DIR).colorize(gray)
    lab = cv2.cvtColor(result, cv2.COLOR_BGR2Lab)
    chroma_distance = np.linalg.norm(
        lab[:, :, 1:].astype(np.float32) - 128.0, axis=2
    )

    assert result.shape == (*gray.shape, 3)
    assert np.mean(chroma_distance > 5.0) > 0.5
