import numpy as np
import pytest

from fovea.tokenizer import quadtree_boxes, sample_patches


@pytest.mark.parametrize("point", [(0, 0), (1, 1), (0.5, 0.5), (0.02, 0.91)])
@pytest.mark.parametrize(("budget", "expected"), [(16, 16), (126, 124), (127, 127), (1100, 1024)])
def test_partition(point, budget, expected):
    boxes = quadtree_boxes(point, budget)
    np.testing.assert_array_equal(boxes, quadtree_boxes(point, budget))
    coverage = np.zeros((512, 512), np.uint16)
    assert len(boxes) == expected
    for x, y, side in boxes:
        assert side in (16, 32, 64, 128)
        assert 0 <= x <= 512 - side and 0 <= y <= 512 - side
        coverage[y:y + side, x:x + side] += 1
    assert np.all(coverage == 1)


def test_focus_and_area_sampling():
    boxes = quadtree_boxes((0, 0))
    assert tuple(boxes[0]) == (0, 0, 16)
    far_corner, = np.flatnonzero((boxes == (384, 384, 128)).all(axis=1))
    scene = np.broadcast_to(np.arange(512)[None, :, None], (512, 512, 3))
    tiles = sample_patches(scene, boxes)
    assert tiles.shape == (127, 16, 16, 3)
    np.testing.assert_array_equal(tiles[0], scene[:16, :16])
    np.testing.assert_allclose(tiles[far_corner, 0, :, 0], 384 + 8 * np.arange(16) + 3.5)


@pytest.mark.parametrize("options", [dict(budget=15), dict(minimum=14), dict(frame=511)])
def test_invalid_geometry(options):
    with pytest.raises(ValueError):
        quadtree_boxes((0.5, 0.5), **options)


def test_invalid_fixation():
    with pytest.raises(ValueError):
        quadtree_boxes((np.nan, 0))
