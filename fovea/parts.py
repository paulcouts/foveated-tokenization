"""Audit CUB part coverage after inference, using the upstream crop512 geometry."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .data import indexed
from .episode import layout


def scene_point(x, y, size, resized_side, crop_offset, scene_side):
    width, height = size
    side = min(size)
    scale = resized_side / side
    left, top = (width - side) // 2, (height - side) // 2
    px = (x - left) * scale - crop_offset
    py = (y - top) * scale - crop_offset
    return (px, py) if 0 <= px < scene_side and 0 <= py < scene_side else None


@lru_cache(maxsize=1024)
def leaf_sizes(fixation, budget):
    sizes = np.zeros((32, 32), dtype=np.uint16)
    for left, top, side in layout(fixation, budget):
        sizes[top//16:(top+side)//16, left//16:(left+side)//16] = side
    return sizes


def audit(rows, examples, root: Path, budget, resized_side, crop_offset, scene_side=512):
    names = indexed(root / "parts" / "parts.txt")
    paths = {e.id: e.path for e in examples}
    visible = defaultdict(list)
    with (root / "parts" / "part_locs.txt").open() as stream:
        for line in stream:
            image, part, x, y, flag = line.split()
            if int(image) in paths and int(flag):
                visible[int(image)].append((names[int(part)], float(x), float(y)))
    points = {}
    for image, path in paths.items():
        with Image.open(path) as im:
            size = im.size
        points[image] = {}
        for name, x, y in visible[image]:
            point = scene_point(x, y, size, resized_side, crop_offset, scene_side)
            if point is not None:
                points[image][name] = point

    groups = {}
    details = []
    for row in rows:
        image = row["id"]
        locations = points[image]
        before = row["first_prediction"] == row["label"]
        after = row["prediction"] == row["label"]
        outcome = {(False, True): "corrected", (True, False): "lost",
                   (True, True): "stayed_correct", (False, False): "stayed_wrong"}[before, after]
        counts = groups.setdefault(row["policy"], {}).setdefault(outcome, dict(
            episodes=0, second_looks=0, assessable_second_looks=0,
            second_looks_with_new_native_detail=0, newly_native_by_part={}))
        counts["episodes"] += 1
        detail = dict(id=image, policy=row["policy"], outcome=outcome,
                      visible_in_scene=len(locations), visible_before_crop=len(visible[image]),
                      acquired_native_parts=[])
        if len(row["fixations"]) == 2:
            counts["second_looks"] += 1
            counts["assessable_second_looks"] += bool(locations)
            first, second = (leaf_sizes(tuple(p), budget) for p in row["fixations"])
            for name, (x, y) in locations.items():
                cell = (int(y)//16, int(x)//16)
                if first[cell] > 16 and second[cell] == 16:
                    detail["acquired_native_parts"].append(name)
                    parts = counts["newly_native_by_part"]
                    parts[name] = parts.get(name, 0) + 1
            counts["second_looks_with_new_native_detail"] += bool(detail["acquired_native_parts"])
        details.append(detail)
    return groups, details
