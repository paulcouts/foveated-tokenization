"""Supervised probe and candidate-ranking training on a frozen aViT."""
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .cache import atomic_file, cache_path


class Records(Dataset):
    def __init__(self, examples, run, split, policy):
        self.paths = [cache_path(run, e) for e in examples if e.split == split]
        self.policy = policy

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        keys = ["first", "second", "label"]
        if self.policy:
            keys += ["spatial", "actions"]
        with np.load(self.paths[index]) as record:
            return {key: torch.from_numpy(np.asarray(record[key])) for key in keys}


class Policy(nn.Module):
    """Score the action grid from current evidence, coordinates and uncertainty."""
    def __init__(self, width, grid, use_species_margin=True):
        super().__init__()
        self.grid = grid
        self.use_species_margin = use_species_margin
        coords = torch.linspace(-1, 1, 16)
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("context", torch.stack([x, y, x.square()+y.square()])[None])
        self.network = nn.Sequential(nn.Conv2d(width + 5, 48, 1), nn.GELU(),
                                     nn.Conv2d(48, 48, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(48, 1, 1))

    def forward(self, spatial, first_logits, classifier_weights):
        features = spatial.float().permute(0, 3, 1, 2)
        logp = first_logits.log_softmax(-1)
        entropy = -(logp.exp()*logp).sum(-1)[:, None, None, None]
        # A pooled linear probe has an exact local decomposition of its logit margin.
        # Bias is constant over space. Positive and negative regions favor different species.
        top = first_logits.topk(2, dim=-1).indices
        direction = classifier_weights[top[:, 0]] - classifier_weights[top[:, 1]]
        margin = (features * direction[:, :, None, None]).sum(1, keepdim=True)
        if not self.use_species_margin:
            margin = torch.zeros_like(margin)
        inputs = torch.cat([features, margin, self.context.expand(len(features), -1, -1, -1),
                            entropy.expand(-1, 1, 16, 16)], 1)
        return F.interpolate(self.network(inputs), size=(self.grid, self.grid),
                             mode="bilinear", align_corners=False).flatten(1)


def probe_and_policy(width, classes, grid, device, use_species_margin=True):
    return (nn.Linear(width, classes).to(device), Policy(width, grid, use_species_margin).to(device))


def objective(stage, batch, probe, policy):
    first = probe(batch["first"])
    second = probe(batch["second"])
    label = batch["label"]
    if stage == "probe":
        repeated = label[:, None].expand_as(second[..., 0])
        loss = (F.cross_entropy(first, label) +
                F.cross_entropy(second.flatten(0, 1), repeated.flatten())) / 2
        score = (second.argmax(-1) == repeated).float().mean()
    else:
        actions = batch["actions"]
        ranks = policy(batch["spatial"], first.detach(), probe.weight.detach()).gather(1, actions)
        with torch.no_grad():
            truth = label[:, None, None].expand(-1, actions.shape[1], 1)
            utility = second.log_softmax(-1).gather(2, truth).squeeze(2)
        # Equal utilities provide no preference. Scale soft targets in log-probability units.
        loss = -(F.softmax(utility / 0.1, dim=1) * ranks.log_softmax(1)).sum(1).mean()
        score = utility.gather(1, ranks.argmax(1)[:, None]).mean()
    return loss, score


def fit(stage, examples, run, probe, policy, epochs, batch_size, device, seed):
    is_policy = stage == "policy"
    probe.requires_grad_(not is_policy)
    model = policy if is_policy else probe
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    generator = torch.Generator().manual_seed(seed)
    loaders = {s: DataLoader(Records(examples, run, s, is_policy), batch_size=batch_size,
                             shuffle=s == "train", generator=generator) for s in ("train", "val")}
    checkpoint = run / f"{stage}-latest.pt"
    best_path = run / f"{stage}-best.pt"
    start, best = 0, float("-inf")
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        generator.set_state(ck["rng"])
        start, best = ck["epoch"], ck["best"]
    for epoch in range(start, epochs):
        record = {"epoch": epoch+1, "stage": stage}
        for split, loader in loaders.items():
            training = split == "train"
            model.train(training)
            total = loss_sum = score_sum = 0
            for batch in loader:
                batch = {k:v.to(device) for k,v in batch.items()}
                with torch.set_grad_enabled(training):
                    loss, score = objective(stage, batch, probe, policy)
                    if not torch.isfinite(loss):
                        raise ValueError(f"nonfinite {stage} objective")
                    if training:
                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                n = len(batch["label"])
                total += n
                loss_sum += loss.item() * n
                score_sum += score.item() * n
            record[split+"_loss"] = loss_sum / total
            record[split+"_score"] = score_sum / total
        if record["val_score"] > best:
            best = record["val_score"]
            atomic_file(best_path, lambda p: torch.save(model.state_dict(), p))
        snapshot = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        epoch=epoch+1, best=best, rng=generator.get_state())
        atomic_file(checkpoint, lambda p: torch.save(snapshot, p))
        with (run / "training.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(record)+"\n")
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()


@torch.inference_mode()
def candidate_diagnostic(examples, run, probe, policy, device, batch_size):
    """Compare choices within identical held-out candidate sets."""
    loader = DataLoader(Records(examples, run, "val", True), batch_size=batch_size)
    totals = dict(center=0., random_expected=0., learned=0., best_true_logp=0.)
    useful = n = 0
    for batch in loader:
        batch = {k:v.to(device) for k,v in batch.items()}
        first = probe(batch["first"])
        logits = probe(batch["second"])
        y = batch["label"]
        correct = logits.argmax(-1) == y[:, None]
        ranks = policy(batch["spatial"], first, probe.weight).gather(1, batch["actions"])
        truth = y[:, None, None].expand(-1, logits.size(1), 1)
        utility = logits.log_softmax(-1).gather(2, truth).squeeze(2)
        totals["center"] += (first.argmax(-1) == y).sum().item()
        totals["random_expected"] += correct.float().mean(1).sum().item()
        for name, scores in (("learned", ranks), ("best_true_logp", utility)):
            totals[name] += correct.gather(1, scores.argmax(1)[:, None]).sum().item()
        useful += (correct.any(1) & ~correct.all(1)).sum().item()
        n += len(y)
    return dict(images=n, images_where_candidate_changes_correctness=useful,
                accuracy={k:v/n for k,v in totals.items()})
