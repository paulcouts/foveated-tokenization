"""Deterministic CUB splits and a small two-location diagnostic dataset."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class Example:
    id: int
    label: int
    split: str
    path: Path


def indexed(path: Path) -> dict[int, str]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, value = line.split(maxsplit=1)
        if int(key) in rows:
            raise ValueError(f"duplicate ID in {path}")
        rows[int(key)] = value
    return rows


def cub(root: Path, seed: int) -> list[Example]:
    names = indexed(root / "images.txt")
    labels = indexed(root / "image_class_labels.txt")
    flags = indexed(root / "train_test_split.txt")
    if names.keys() != labels.keys() or names.keys() != flags.keys():
        raise ValueError("CUB metadata IDs disagree")
    groups = {}
    for key in sorted(names):
        if flags[key] == "1":
            groups.setdefault(labels[key], []).append(key)
        elif flags[key] != "0":
            raise ValueError(f"invalid split for {key}")
    rng = np.random.default_rng(seed)
    val = set()
    for group in groups.values():
        if len(group) < 2:
            raise ValueError("need at least two training images per class")
        val.update(rng.permutation(group)[:max(1, round(len(group) * 0.15))])
    return [Example(i, int(labels[i]) - 1,
                    "test" if flags[i] == "0" else "val" if i in val else "train",
                    root / "images" / names[i]) for i in sorted(names)]


def synthetic(root: Path, seed: int, count: int = 160) -> list[Example]:
    """Coarse colored cue identifies which of two striped squares carries the label."""
    root.mkdir(parents=True, exist_ok=True)
    examples = []
    for i in range(count):
        rng = np.random.default_rng([seed, i])
        path = root / f"{seed}-{i}.png"
        label = i % 2
        positions = [(int(rng.integers(25, 165)), int(rng.integers(30, 440))),
                     (int(rng.integers(280, 440)), int(rng.integers(30, 440)))]
        target = int(rng.integers(2))
        if not path.exists():
            scene = Image.new("RGB", (512, 512), (96, 96, 96))
            draw = ImageDraw.Draw(scene)
            for j, (x, y) in enumerate(positions):
                color = (180, 85, 70) if j == target else (65, 100, 170)
                draw.rectangle((x-8, y-8, x+39, y+39), fill=color)
                vertical = label if j == target else int(rng.integers(2))
                for stripe in range(32):
                    value = 220 if stripe % 2 else 30
                    start = (x+stripe, y) if vertical else (x, y+stripe)
                    end = (x+stripe, y+31) if vertical else (x+31, y+stripe)
                    draw.line((start, end), fill=(value,)*3)
            scene.save(path)
        split = "train" if i % 10 < 6 else "val" if i % 10 < 8 else "test"
        examples.append(Example(i, label, split, path))
    return examples
