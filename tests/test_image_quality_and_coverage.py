import csv

import numpy as np
import pytest
from PIL import Image

from src.evaluation.image_quality import fid, kid
from src.filtering.coverage import accepted_images


def test_small_sample_fid_matches_scalar_gaussian_formula():
    x = np.array([[0.0], [2.0], [4.0]])
    y = 2 * x + 3
    expected = (x.mean() - y.mean()) ** 2 + (x.std(ddof=1) - y.std(ddof=1)) ** 2
    assert fid(x, y) == pytest.approx(expected)
    assert fid(y, x) == pytest.approx(expected)
    assert fid(x, x) == pytest.approx(0)


def test_unbiased_kid_omits_self_pairs():
    x = np.array([[0.0], [1.0]])
    y = np.array([[2.0], [3.0]])
    assert kid(x, y) == pytest.approx(1 + 343 - (1 + 1 + 27 + 64) / 2)
    with pytest.raises(ValueError):
        kid(x, [[np.nan], [1]])


def test_filter_report_must_match_disk(tmp_path):
    folder = tmp_path / "class_a"
    folder.mkdir()
    Image.new("RGB", (256, 256)).save(folder / "seed0042.png")
    report = tmp_path / "filter_report.csv"
    with report.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "requested", "predicted", "accepted", "reasons"])
        writer.writerow(["source/class_a/seed0042.png", "class_a", "class_a", True, ""])
    assert accepted_images(tmp_path, ["class_a"]) == {("class_a", "seed0042.png")}
    Image.new("RGB", (256, 256)).save(folder / "seed0043.png")
    with pytest.raises(ValueError, match="CSV"):
        accepted_images(tmp_path, ["class_a"])
