"""Prepare, train and evaluate the frozen-aViT second-fixation experiment."""
import argparse
import json
from pathlib import Path

from .cache import atomic_file, cache_path, digest, prepare, write_json
from .data import cub, indexed, synthetic
from .bird_report import save_report, top_species
from .episode import Observer
from .metrics import choose_threshold, paired_comparisons, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "prepare", "train", "evaluate", "predict"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--html", type=Path, help="save a visual species report for predict")
    args = parser.parse_args()
    try:
        import torch
        from .learning import candidate_diagnostic, fit, probe_and_policy
        from .evaluation import evaluate, predict
    except ModuleNotFoundError as exc:
        parser.exit(2, f"Missing training dependency {exc.name}. Install the upstream aViT environment.\n")
    import numpy as np
    config = json.loads(args.config.read_text())
    paths = {key: Path(config[key]).expanduser().resolve() for key in ("data", "checkpoint", "stats", "run")}
    run = paths["run"]
    run.mkdir(parents=True, exist_ok=True)
    seed, grid, budget = config["seed"], config["grid"], config["budget"]
    if not 2 <= config["candidates"] <= grid**2 or config["epochs"] < 1 or config["batch"] < 1:
        parser.error("invalid candidates, epochs or batch size")
    torch.manual_seed(seed)
    device = config.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    ck = run / "experiment.pt"

    def observer():
        return Observer(paths["checkpoint"], paths["stats"], device)

    if config["dataset"] not in ("cub", "synthetic"):
        parser.error("dataset must be cub or synthetic")
    examples = [] if args.stage == "predict" else (
        cub(paths["data"], seed) if config["dataset"] == "cub" else synthetic(paths["data"], seed))
    signature = {"settings": {k:v for k,v in config.items() if k != "device"},
                 "backbone_sha256": digest(paths["checkpoint"]), "stats_sha256": digest(paths["stats"])}
    manifest = run / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("run configuration or weights changed; select a new run directory")
    elif args.stage in ("all", "prepare"):
        write_json(manifest, signature)
    else:
        parser.error("prepare this run first")

    if args.stage in ("prepare", "all"):
        backend = observer()
        from .replay import verify_replay
        scene = backend.scene(next(e.path for e in examples if e.split == "train"))
        write_json(run / "replay.json", verify_replay(backend.model, scene, budget=budget))
        prepare(backend, examples, run, budget, grid, config["candidates"], seed)
        del backend

    if args.stage in ("train", "all"):
        with np.load(cache_path(run, next(e for e in examples if e.split == "train"))) as sample:
            width = int(sample["first"].size)
        classes = max(e.label for e in examples if e.split == "train") + 1
        if config["dataset"] == "cub":
            raw_names = indexed(paths["data"] / "classes.txt")
            names = [raw_names[i+1].partition(".")[2].replace("_", " ") for i in range(classes)]
        else:
            names = ["horizontal stripes", "vertical stripes"]
        probe, policy = probe_and_policy(width, classes, grid, device, config.get("use_species_margin", True))
        for stage in ("probe", "policy"):
            fit(stage, examples, run, probe, policy, config["epochs"], config["batch"], device, seed)
        write_json(run / "candidate-diagnostic.json",
                   candidate_diagnostic(examples, run, probe, policy, device, config["batch"]))
        atomic_file(ck, lambda p: torch.save(dict(width=width, classes=classes, names=names,
                    probe=probe.state_dict(), policy=policy.state_dict()), p))

    if args.stage in ("predict", "evaluate", "all"):
        weights = torch.load(ck, map_location=device, weights_only=True)
        probe, policy = probe_and_policy(weights["width"], weights["classes"], grid, device,
                                         config.get("use_species_margin", True))
        probe.load_state_dict(weights["probe"])
        policy.load_state_dict(weights["policy"])
        probe.eval()
        policy.eval()
        backend = observer()
        if args.stage == "predict":
            if not args.image:
                parser.error("--image is required for predict")
            threshold = json.loads((run / "threshold.json").read_text())["threshold"]
            scene = backend.scene(args.image)
            row, first, final = predict(backend, scene, probe, policy, "adaptive",
                                config, device, 0, threshold)
            row.update(first_species=top_species(first, weights["names"]),
                       final_species=top_species(final, weights["names"]))
            if args.html:
                save_report(args.html, scene, row, first, final, weights["names"], budget)
            print(json.dumps(row, indent=2))
            return
        val = [e for e in examples if e.split == "val"]
        test = [e for e in examples if e.split == "test"]
        warm = backend.scene(val[0].path)
        for _ in range(3):
            predict(backend, warm, probe, policy, "learned", config, device, val[0].id)
        validation = evaluate(backend, val, probe, policy, ["learned"], config, device, 2.)
        threshold = choose_threshold(validation, config["token_price"])
        write_json(run / "threshold.json", {"threshold":threshold})
        modes = ["center", "fixed", "coverage", "random", "learned", "adaptive"]
        rows = evaluate(backend, test, probe, policy, modes, config, device, threshold)
        atomic_file(run / "predictions.jsonl", lambda p: p.write_text(
            "".join(json.dumps(r)+"\n" for r in rows), encoding="utf8"))
        summary = report(rows)
        write_json(run / "paired-comparisons.json", paired_comparisons(rows, seed))
        if config["dataset"] == "cub":
            from avit.fovea import CROP_FROM, CROP_OFF
            from .parts import audit
            frame = backend.model.frame
            part_summary, part_rows = audit(rows, test, paths["data"], budget,
                                           CROP_FROM if frame.crop else frame.scene,
                                           CROP_OFF if frame.crop else 0, frame.scene)
            write_json(run / "part-summary.json", part_summary)
            atomic_file(run / "part-observations.jsonl", lambda p: p.write_text(
                "".join(json.dumps(r)+"\n" for r in part_rows), encoding="utf8"))
        write_json(run / "summary.json", summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
