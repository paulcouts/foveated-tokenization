"""Live inference; each policy pays for every glimpse it actually executes."""
from time import perf_counter

import numpy as np
import torch

from .episode import action_points, coverage_scores, layout, policy_input


def synchronize(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elif device.startswith("mps"):
        torch.mps.synchronize()


@torch.inference_mode()
def predict(observer, scene, probe, policy, mode, config, device, image_id, threshold=2.):
    budget, grid, seed = config["budget"], config["grid"], config["seed"]
    points = action_points(grid)
    synchronize(device)
    start = perf_counter()
    first, state, tokens = observer.glimpse(scene, (256, 256), budget)
    dense = torch.as_tensor(first.mean(axis=(0, 1)), device=device)
    logits = probe(dense)
    before = logits.softmax(-1).cpu().numpy()
    after = before
    initial = tokens
    trajectory = [[256, 256]]
    if mode != "center" and (mode != "adaptive" or before.max() < threshold):
        if mode in ("learned", "adaptive"):
            spatial = torch.as_tensor(policy_input(first), device=device)
            action = int(policy(spatial[None], logits[None], probe.weight).argmax())
        elif mode == "coverage":
            action = int(coverage_scores(points, layout((256, 256), budget)).argmax())
        elif mode == "random":
            action = int(np.random.default_rng([seed, image_id]).integers(len(points)))
        elif mode == "fixed":
            # A repeatable upper-center look for approximately centered birds.
            action = int(np.square(points - (256, 128)).sum(axis=1).argmin())
        else:
            raise ValueError(f"unknown policy {mode}")
        point = points[action]
        trajectory.append(point.tolist())
        second, _, used = observer.glimpse(scene, point, budget, state)
        tokens += used
        after = probe(torch.as_tensor(second.mean(axis=(0, 1)), device=device)).softmax(-1).cpu().numpy()
    synchronize(device)
    elapsed = (perf_counter()-start)*1000
    return dict(id=image_id, policy=mode, fixations=trajectory, steps=len(trajectory),
                first_tokens=initial, tokens=tokens, milliseconds=elapsed,
                first_prediction=int(before.argmax()), prediction=int(after.argmax()),
                first_confidence=float(before.max()), confidence=float(after.max())), before, after


def evaluate(observer, examples, probe, policy, modes, config, device, threshold):
    rows = []
    for index, example in enumerate(examples):
        scene = observer.scene(example.path)
        # Rotate order to spread warm-cache and thermal effects across methods.
        for mode in modes[index%len(modes):] + modes[:index%len(modes)]:
            row, first, final = predict(observer, scene, probe, policy, mode, config, device,
                                        example.id, threshold)
            row.update(label=example.label, true_gain=float(final[example.label]-first[example.label]))
            rows.append(row)
    return rows
