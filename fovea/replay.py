"""Verify that two aViT glimpses can be replayed across a canvas handoff."""

import argparse
import json
from pathlib import Path

import numpy as np

from .tokenizer import quadtree_boxes


def verify_replay(model, scene, second=(128, 352), budget=127) -> dict:
    """Compare dense features after each step using the upstream inference API."""
    side = model.frame.scene
    if side != 512:
        raise ValueError("this experiment requires a 512-pixel checkpoint frame")
    points = np.array([(side // 2, side // 2), second])
    if not np.issubdtype(points.dtype, np.integer) or np.any((points < 0) | (points >= side)):
        raise ValueError("fixations must be integer pixel positions inside the frame")
    boxes = [[quadtree_boxes(point / side, budget, frame=side)] for point in points]
    options = dict(return_boxes=True, return_canvas=False, to_cpu=True)
    joint = model.run(scene, points, boxes=boxes, **options)
    first = model.run(scene, points[:1], boxes=boxes[:1], **options)
    last = model.run(scene, points[1:], boxes=boxes[1:], canvas=first["last"], **options)
    tokens = [len(step[0]) for step in boxes]
    np.testing.assert_array_equal(joint["tokens"], [tokens])
    errors = []
    expected_grid = side // 16
    features = np.asarray(joint["features"])
    if (features.ndim != 5 or features.shape[:4] != (1, 2, expected_grid, expected_grid)
            or features.shape[-1] == 0 or not np.isfinite(features).all()):
        raise ValueError(f"invalid dense feature output with shape {features.shape}")
    for step, split in enumerate((first, last)):
        np.testing.assert_array_equal(split["tokens"], [[tokens[step]]])
        actual = np.asarray(split["features"])
        expected = features[:, step:step + 1]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5, equal_nan=False)
        errors.append(float(np.max(np.abs(actual - expected))))
    return dict(fixations_px=points.tolist(), tokens=tokens, total_tokens=sum(tokens),
                feature_shape=list(features.shape), max_abs_error=errors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--second", type=int, nargs=2, default=(128, 352), metavar=("X", "Y"))
    parser.add_argument("--budget", type=int, default=127)
    args = parser.parse_args()
    try:
        import avit
    except ModuleNotFoundError as exc:
        parser.exit(2, f"Missing inference dependency {exc.name}. Use the upstream aViT environment.\n")
    model = avit.load(str(args.checkpoint), stats=str(args.stats))
    scene = avit.scene_from_image(str(args.image), model.frame)
    report = verify_replay(model, scene, args.second, args.budget)
    report.update(image=str(args.image), checkpoint=str(args.checkpoint), stats=str(args.stats))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
