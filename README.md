# Foveated tokenization

## A second look for bird identification

A field-camera photograph can contain a bird whose overall shape fits several species. This project asks where to spend one additional high-detail glimpse. The application predicts a CUB species, optionally inspects another region, and shows a birder the patch layout and species ranking after each look. A wing bar or crown marking is an example of a detail the system could acquire. A fixation overlay indicates sampling location; identifying a specific field mark requires separate evidence.

The pretrained encoder and spatial canvas come from [Active Vision Transformers](https://github.com/nmjfry/active-vision-transformers). This repository adds the species classifier, budgeted acquisition experiment, learned second-fixation controller, confidence-based stopping, paired evaluation and per-photo species report. See the [design and longer-term research plan](docs/architecture.md).

## Train and evaluate

Use the authors' aViT environment with PyTorch and a 512-pixel DINOv3 aViT checkpoint with matching statistics. Place the extracted CUB-200-2011 dataset and weights at the paths in [configs/cub.json](configs/cub.json), or edit those paths. Run from the project root. Use a fresh run directory for a new configuration.

```shell
python -m fovea.experiment all --config configs/cub.json
python -m fovea.experiment predict --config configs/cub.json --image bird.jpg --html results/bird.html
```

The stages can also run separately with `prepare`, `train` and `evaluate`. The first stage verifies canvas replay, caches training and validation features, and records the checkpoint and statistics hashes. Each candidate second glimpse starts from the same center canvas. Completed image caches and epoch checkpoints can be reused after an interruption. Preparation uses one center and eight candidate glimpses per training or validation image by default. The 16×16 half-precision policy map takes about 384 KiB per cached image for a 768-channel encoder. The same pipeline supports the generated two-location diagnostic dataset by selecting `synthetic` and changing the data and run directories.

The linear classifier learns from pooled features after the center and candidate glimpses. With the classifier frozen, a convolutional controller scores locations using the first spatial map, coordinates and classifier entropy. Its training targets rank the sampled candidate locations by the classifier's true-species log probability. At inference the controller sees only first-glimpse evidence. The held-out validation diagnostic measures the opportunity available among the sampled locations and how much of it the controller captures.

The controller also receives a spatial comparison of the two leading species. At each location it projects the local canvas feature onto the difference between their classifier weights. For a linear classifier on pooled features, the mean of this map plus the bias difference equals the first species' logit advantage. This tells the controller where the current evidence favors each candidate. Training determines which new fixation actually improves identification. Set `use_species_margin` to false in a separate run with the same seed to measure the contribution of this signal.

Evaluation selects a stop threshold on validation images before scoring the official test images. It compares center only, a fixed upper-center look, random, coverage-guided, learned and adaptive acquisition. Each executed glimpse costs the same number of visual tokens. The threshold trades accuracy against the configured token price. The runner executes each policy live and skips the second call when the threshold is met.

Each run produces training logs, best and resumable head checkpoints, a validation candidate diagnostic, per-image predictions and a summary of accuracy, recovered and lost identifications, calibration, tokens and latency. Latencies cover batch-one inference from a decoded, preprocessed scene, including feature transfer and policy selection. The report gives the classifier's top species from the 200 supported classes. Use independent seeds for final comparisons. The SLURM wrapper accepts the same config through the CONFIG environment variable.

CUB evaluation also records which annotated bird parts gained native resolution on the second look. For example, a bill point sampled in a 64-pixel leaf on the first glimpse and a 16-pixel leaf on the second counts as newly resolved. The audit maps visible part locations through the same center-square resize and crop as the installed aViT frame. It excludes invisible points and records visible counts before and after cropping. The per-image file `part-observations.jsonl` and grouped `part-summary.json` separate corrected identifications, lost identifications, and cases whose correctness stayed the same. The paired-comparisons.json file records wins, losses, ties and image-bootstrap intervals for the accuracy difference against each equal-budget baseline. This measures which anatomical locations received detail and how often each policy was correct. Establishing which marking caused a prediction change requires a separate intervention.

## Run the reference tokenizer

From the project root with Python 3.11 or newer, run:

```shell
python -m pip install -r requirements.txt
python -m pytest -q
python -m fovea.preview photo.jpg results/glimpse.png --fixation 0.25 0.70 --budget 127
```

The preview center-crops the input to a 512-pixel square. Orange outlines mark the leaves. Each leaf contributes one 16×16 area-averaged RGB patch. Fixations use normalized horizontal and vertical coordinates measured from the upper-left. The default tree starts at 16 leaves and adds three per split until the next split would exceed the budget.

`quadtree_boxes` returns an integer array of pixel-space (left, top, side) triples suitable for the upstream custom-box interface. For a single scene and glimpse, pass `boxes=[[boxes]]` along with the corresponding pixel-space fixation to the upstream model. The standalone preview requires no weights.

## Check two-glimpse replay

In the authors' [aViT environment](https://github.com/nmjfry/active-vision-transformers#install), use a 512-pixel checkpoint and the statistics from its training run. Run from this project directory:

```shell
python -m fovea.replay photo.jpg --checkpoint best.pt --stats stats_dinov3_vitb16_crop512.pt --second 128 352
```

The harness runs a center glimpse and the selected second glimpse together, then repeats them as two calls carrying the first canvas into the second. It checks the reported visual-token counts and dense feature maps at both steps. The JSON output records the inputs, coordinates, token counts, feature shape and maximum absolute discrepancy per step. A mismatch exits with an error. The unit tests exercise the harness with a test double. The command above exercises the pretrained model.
