"""Reference quadtree layout and integer area sampler for square RGB scenes."""

import heapq
import math

import numpy as np


def quadtree_boxes(
    fixation: tuple[float, float], budget: int = 127, *,
    frame: int = 512, roots: int = 4, minimum: int = 16,
) -> np.ndarray:
    """Return [N,3] integer (left, top, side) boxes for normalized (x,y)."""
    if min(frame, roots, minimum) < 1 or frame % roots:
        raise ValueError("frame must be divisible by the positive root count")
    root_side = frame // roots
    ratio, remainder = divmod(root_side, minimum)
    if remainder or ratio == 0 or ratio & (ratio - 1):
        raise ValueError("root side must be a power-of-two multiple of minimum")
    if budget < roots * roots:
        raise ValueError("budget cannot cover the root grid")
    fx, fy = fixation
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (fx, fy)):
        raise ValueError("fixation must be finite and inside the unit square")
    fx, fy = fx * frame, fy * frame
    candidates = []
    leaves = set()

    def insert(x: int, y: int, side: int) -> None:
        leaves.add((x, y, side))
        if side > minimum:
            dx = max(x - fx, fx - x - side, 0)
            dy = max(y - fy, fy - y - side, 0)
            priority = side**2 / (dx**2 + dy**2 + 1e-8 * frame**2)
            heapq.heappush(candidates, (-priority, -side, y, x))

    for y in range(0, frame, root_side):
        for x in range(0, frame, root_side):
            insert(x, y, root_side)
    while candidates and len(leaves) + 3 <= budget:
        _, negative_side, y, x = heapq.heappop(candidates)
        side = -negative_side
        leaves.remove((x, y, side))
        half = side // 2
        for top in (y, y + half):
            for left in (x, x + half):
                insert(left, top, half)
    return np.asarray(sorted(leaves, key=lambda box: (box[1], box[0])), dtype=np.int64)


def sample_patches(scene: np.ndarray, boxes: np.ndarray, patch: int = 16) -> np.ndarray:
    """Area-average RGB pixels into [N,patch,patch,3] float32 patches."""
    if scene.ndim != 3 or scene.shape[2] != 3 or patch < 1:
        raise ValueError("expected RGB image and positive canonical patch size")
    tiles = []
    for x, y, side in boxes:
        if min(x, y) < 0 or side < patch or side % patch:
            raise ValueError("invalid patch geometry or incompatible canonical size")
        if x + side > scene.shape[1] or y + side > scene.shape[0]:
            raise ValueError("box extends outside scene")
        block = scene[y:y + side, x:x + side]
        factor = side // patch
        tiles.append(block.reshape(patch, factor, patch, factor, 3).mean(
            axis=(1, 3), dtype=np.float32
        ))
    return np.stack(tiles)
