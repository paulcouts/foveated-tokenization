"""Render one classification episode from measured model outputs."""
import base64
from html import escape
import io

import numpy as np
from PIL import Image, ImageDraw

from .episode import layout


def top_species(probabilities, names, count=3):
    return [dict(name=names[int(i)], probability=float(probabilities[i]))
            for i in np.argsort(-probabilities)[:count]]


def save_report(path, scene, row, before, after, names, budget):
    pixels = np.asarray(scene).transpose(1, 2, 0)
    steps = []
    for i, point in enumerate(row["fixations"]):
        image = Image.fromarray(pixels.copy())
        draw = ImageDraw.Draw(image)
        for x, y, side in layout(tuple(point), budget):
            draw.rectangle((x, y, x+side-1, y+side-1), outline="#aaa99c")
        x, y = point
        draw.ellipse((x-6, y-6, x+6, y+6), fill="#ee582d", outline="white", width=2)
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        ranking = top_species(before if i == 0 else after, names)
        species = "".join(f"<li>{escape(s['name'])} ({s['probability']:.1%})</li>" for s in ranking)
        steps.append(f'<section><h2>Glimpse {i+1}</h2><img alt="Patch layout and fixation" '
                     f'src="data:image/jpeg;base64,{data}"><ol>{species}</ol></section>')
    outcome = ""
    if "label" in row:
        known = names[row["label"]]
        outcome = f"<p>Recorded species: {escape(known)}. Final prediction " + (
            "correct." if row["label"] == row["prediction"] else "incorrect.") + "</p>"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('<!doctype html><meta charset="utf-8"><meta name="viewport" '
                    'content="width=device-width, initial-scale=1"><title>Bird identification</title>'
                    '<style>body{font:1rem system-ui;max-width:70rem;margin:2rem auto;padding:0 1rem}'
                    'main{display:flex;gap:2rem;flex-wrap:wrap}section{flex:1;min-width:17rem}'
                    'img{width:100%;height:auto}li{margin:.4rem}</style><h1>Bird identification</h1>'
                    f'<p>{row["tokens"]} visual tokens across {row["steps"]} glimpse(s). '
                    'The dot marks the fixation and the outlines show the sampled regions.</p>'
                    + outcome + '<main>' + ''.join(steps) + '</main>', encoding="utf8")
