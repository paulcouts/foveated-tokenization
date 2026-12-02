"""Render the effective resolution and patch boundaries of one glimpse."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .tokenizer import quadtree_boxes, sample_patches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixation", nargs=2, type=float, default=(0.5, 0.5))
    parser.add_argument("--budget", type=int, default=127)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        scene = ImageOps.fit(image.convert("RGB"), (512, 512))
    boxes = quadtree_boxes(args.fixation, args.budget)
    preview = Image.new("RGB", scene.size)
    for (x, y, side), tile in zip(boxes, sample_patches(np.asarray(scene), boxes)):
        patch = Image.fromarray(tile.round().astype(np.uint8))
        preview.paste(patch.resize((side, side), Image.Resampling.NEAREST), (x, y))
    draw = ImageDraw.Draw(preview)
    for x, y, side in boxes:
        draw.rectangle((x, y, x + side - 1, y + side - 1), outline="orange")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    preview.save(args.output)
    print(f"{len(boxes)} visual tokens; saved {args.output}")


if __name__ == "__main__":
    main()
