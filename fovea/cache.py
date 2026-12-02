"""Compact, independently resumable training examples for counterfactual actions."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .episode import action_points, candidates, policy_input


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_file(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, value):
    atomic_file(path, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def collect(observer, example, budget, grid, count, seed):
    scene = observer.scene(example.path)
    first, state, _ = observer.glimpse(scene, (256, 256), budget)
    actions = candidates(example.id, seed, count, grid)
    points = action_points(grid)
    pooled = []
    for action in actions:
        features, _, _ = observer.glimpse(scene, points[action], budget, state)
        pooled.append(features.mean(axis=(0, 1)))
    return dict(first=first.mean(axis=(0, 1)), spatial=policy_input(first).astype("float16"),
                second=np.stack(pooled), actions=actions, label=np.int64(example.label))


def cache_path(run, example):
    return run / "cache" / example.split / f"{example.id}.npz"


def prepare(observer, examples, run, budget, grid, count, seed):
    for example in examples:
        if example.split == "test":
            continue
        path = cache_path(run, example)
        if path.exists():
            continue
        data = collect(observer, example, budget, grid, count, seed)
        def save(tmp):
            with tmp.open("wb") as stream:
                np.savez(stream, **data)
        atomic_file(path, save)
