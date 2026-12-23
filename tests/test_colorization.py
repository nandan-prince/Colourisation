from pathlib import Path

import numpy as np
import pytest

from BW_to_colour import Colorizer, colorize_file


class FakeNet:
    """Small deterministic stand-in for the 129 MB inference network."""

    def setInput(self, blob):
        self.blob = blob

    def forward(self):
        result = np.zeros((1, 2, 56, 56), dtype=np.float32)
        result[:, 0] = 18.0
        result[:, 1] = -12.0
        return result


def colorizer_with_fake_net():
    colorizer = Colorizer.__new__(Colorizer)
    colorizer.net = FakeNet()
    return colorizer


def test_colorize_preserves_size_and_returns_color():
    gray = np.tile(np.arange(96, dtype=np.uint8), (64, 1))
    result = colorizer_with_fake_net().colorize(gray)

    assert result.shape == (64, 96, 3)
    assert result.dtype == np.uint8
    assert np.any(result[:, :, 0] != result[:, :, 2])


def test_colorize_rejects_wrong_dtype():
    gray = np.zeros((8, 8), dtype=np.float32)
    with pytest.raises(TypeError, match="uint8"):
        colorizer_with_fake_net().colorize(gray)


def test_colorize_file_reports_missing_input(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Could not read"):
        colorize_file(tmp_path / "missing.png", tmp_path / "out.png", tmp_path)
