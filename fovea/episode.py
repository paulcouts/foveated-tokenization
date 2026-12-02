"""Single-scene upstream inference and fixed-budget action geometry."""
from functools import lru_cache

import numpy as np

from .tokenizer import quadtree_boxes


@lru_cache(maxsize=1024)
def layout(point: tuple[int, int], budget: int):
    return quadtree_boxes(np.asarray(point) / 512, budget)


def action_points(grid: int) -> np.ndarray:
    if not 2 <= grid <= 32:
        raise ValueError("action grid must be between 2 and 32")
    centers = ((np.arange(grid) + 0.5) * 512 / grid).astype(int)
    return np.array([(x, y) for y in centers for x in centers])


def candidates(image_id: int, seed: int, count: int, grid: int) -> np.ndarray:
    return np.random.default_rng([seed, image_id]).choice(grid**2, size=count, replace=False)


def coverage_scores(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Prefer a coarse first-glimpse leaf; break ties by distance from center."""
    result = np.zeros(len(points))
    for x, y, side in boxes:
        inside = ((points >= (x, y)) & (points < (x+side, y+side))).all(axis=1)
        result[inside] = side
    return result + ((points - 256)**2).sum(axis=1) / 512**2


class Observer:
    def __init__(self, checkpoint, stats, device):
        import avit
        self.avit = avit
        self.model = avit.load(str(checkpoint), stats=str(stats), device=device)
        if self.model.frame.scene != 512:
            raise ValueError("expected 512-pixel inference frame")

    def scene(self, path):
        return self.avit.scene_from_image(str(path), self.model.frame)

    def glimpse(self, scene, point, budget, state=None):
        boxes = layout(tuple(point), budget)
        output = self.model.run(scene, [point], boxes=[[boxes]], canvas=state,
                                return_canvas=False, return_boxes=True)
        features = np.asarray(output["features"])[0, 0]
        if features.shape[:2] != (32, 32) or not np.isfinite(features).all():
            raise ValueError("invalid dense features")
        tokens = int(output["tokens"][0, 0])
        if tokens != len(boxes):
            raise ValueError("backend token count disagrees with layout")
        return features, output["last"], tokens


def policy_input(features: np.ndarray) -> np.ndarray:
    """Average 2x2 canvas neighborhoods into a 16x16 decision map."""
    return features.reshape(16, 2, 16, 2, -1).mean(axis=(1, 3))
