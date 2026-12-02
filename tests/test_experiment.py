from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fovea.bird_report import save_report
from fovea.cache import cache_path, collect, prepare
from fovea.data import Example, cub, synthetic
from fovea.episode import action_points, coverage_scores, layout
from fovea.metrics import choose_threshold, metrics


class ObserverContract:
    """Expose the predecessor state so a chained candidate rollout fails the test."""
    def scene(self, path):
        return path

    def glimpse(self, scene, point, budget, state=None):
        value = sum(point) + (0 if state is None else int(state))
        return np.full((32, 32, 3), value, dtype=np.float32), value, budget


def test_counterfactual_candidates_and_cache(tmp_path):
    example = Example(7, 2, "train", Path("unused"))
    observer = ObserverContract()
    data = collect(observer, example, 127, 16, 8, 42)
    assert len(set(data["actions"])) == 8
    np.testing.assert_equal(data["second"][:, 0], 512 + action_points(16)[data["actions"]].sum(1))
    test = Example(8, 1, "test", Path("unused"))
    prepare(observer, [example, test], tmp_path, 127, 16, 8, 42)
    with np.load(cache_path(tmp_path, example)) as saved:
        for key, value in data.items():
            np.testing.assert_equal(value, saved[key])
    assert not cache_path(tmp_path, test).exists()


def test_dataset_split(tmp_path):
    (tmp_path/"images.txt").write_text("1 a.jpg\n2 b.jpg\n3 c.jpg\n")
    (tmp_path/"train_test_split.txt").write_text("1 1\n2 1\n3 0\n")
    (tmp_path/"image_class_labels.txt").write_text("1 1\n2 1\n3 1\n")
    samples = cub(tmp_path, 42)
    assert sorted(e.split for e in samples) == ["test", "train", "val"]
    assert samples[-1].split == "test"
    synthetic_samples = synthetic(tmp_path/"synthetic", 42, 10)
    assert {e.split for e in synthetic_samples} == {"train","val","test"}
    assert Image.open(synthetic_samples[0].path).size == (512,512)


def test_stopping_and_metrics():
    rows = [dict(first_confidence=0.95, first_prediction=1, prediction=1, label=1),
            dict(first_confidence=0.6, first_prediction=1, prediction=0, label=0)]
    for row in rows:
        row.update(tokens=254, first_tokens=127, steps=2, milliseconds=1.2, confidence=0.9, true_gain=0.2)
    assert 0.6 < choose_threshold(rows, 0.05) <= 0.95
    assert metrics(rows)["recovered"] == 1
    assert metrics(rows)["ece"] == pytest.approx(0.1)


def test_coverage_and_report(tmp_path):
    scores = coverage_scores(action_points(16), layout((256,256), 127))
    assert scores[0] > scores[119]
    path = tmp_path/"bird.html"
    row = dict(fixations=[[256,256],[16,16]], steps=2, tokens=254, prediction=1, label=1)
    save_report(path, np.zeros((3,512,512), dtype=np.uint8), row,
                np.array([0.7,0.3]), np.array([0.1,0.9]), ["A","B"], 127)
    contents = path.read_text()
    assert contents.count("data:image/jpeg;base64,") == 2
    assert "B (90.0%)" in contents and "Final prediction correct" in contents
