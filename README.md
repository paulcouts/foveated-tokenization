# Foveated tokenization

Can a learned second fixation improve fine-grained bird classification at a fixed visual-token budget? This project builds on the externally controlled glimpses and spatial canvas in [Active Vision Transformers](https://github.com/nmjfry/active-vision-transformers). The experiment design and implementation milestones are in [docs/architecture.md](docs/architecture.md).

## Run the reference tokenizer

From the project root with Python 3.11 or newer, run:

```shell
python -m pip install -r requirements.txt
python -m pytest -q
python -m fovea.preview photo.jpg results/glimpse.png --fixation 0.25 0.70 --budget 127
```

The preview center-crops the input to a 512-pixel square. Orange outlines mark the leaves. Each leaf contributes one 16×16 area-averaged RGB patch. Fixations use normalized horizontal and vertical coordinates measured from the upper-left. The default tree starts at 16 leaves and adds three per split until the next split would exceed the budget.

`quadtree_boxes` returns an integer array of pixel-space (left, top, side) triples suitable for the upstream custom-box interface. For a single scene and glimpse, pass `boxes=[[boxes]]` along with the corresponding pixel-space fixation to the upstream model. The standalone preview requires no weights. The next integration milestone is a two-glimpse replay using the upstream checkpoint and its matching statistics, followed by the CUB classifier and policy comparison.

## Check two-glimpse replay

In the authors' [aViT environment](https://github.com/nmjfry/active-vision-transformers#install), use a 512-pixel checkpoint and the statistics from its training run. Run from this project directory:

```shell
python -m fovea.replay photo.jpg --checkpoint best.pt --stats stats_dinov3_vitb16_crop512.pt --second 128 352
```

The harness runs a center glimpse and the selected second glimpse together, then repeats them as two calls carrying the first canvas into the second. It checks the reported visual-token counts and dense feature maps at both steps. The JSON output records the inputs, coordinates, token counts, feature shape and maximum absolute discrepancy per step. A mismatch exits with an error. The unit tests exercise the harness with a test double. The command above exercises the pretrained model.
