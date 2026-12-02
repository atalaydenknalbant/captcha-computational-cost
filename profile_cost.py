"""Measure how input and output sizes change latency and peak GPU memory."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from workload import Workload, measure_trial


SWEEPS = {"image_side": (112, 168, 224, 280), "prompt_target_tokens": (128, 256, 512, 1024),
          "generated_tokens": (16, 32, 64, 128), "dataset_count": (1, 2, 4, 8)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--sample", nargs=3, action="append", required=True, metavar=("NAME", "IMAGE", "PROMPT_FILE"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--sweep", choices=SWEEPS)
    cli.add_argument("--value", type=int, help="Measure a single level of the selected sweep.")
    cli.add_argument("--dry-run", action="store_true", help="Check local inputs and print the trial design.")
    args = cli.parse_args()
    if not args.checkpoint.is_dir():
        cli.error("--checkpoint must be a local model or adapter directory")
    if args.value is not None and (not args.sweep or args.value not in SWEEPS[args.sweep]):
        cli.error("--value must be a study level of --sweep")
    samples = {}
    for name, image_path, prompt_path in args.sample:
        if name in samples:
            cli.error(f"Duplicate sample name: {name}")
        image = Path(image_path).resolve(strict=True)
        prompt = Path(prompt_path).read_text(encoding="utf-8-sig").strip()
        if not prompt:
            cli.error(f"Empty prompt for {name}")
        samples[name] = (image, prompt)
    levels = [(key, level) for key, values in SWEEPS.items() for level in values
              if (not args.sweep or key == args.sweep) and (args.value is None or level == args.value)]
    plan = {"samples": {name: {"image_sha256": sha256(image.read_bytes()).hexdigest(),
                               "prompt_sha256": sha256(prompt.encode()).hexdigest()}
                        for name, (image, prompt) in samples.items()},
            "levels": levels, "warmup_per_setting": 2, "trials_per_setting": 5,
            "measured_trials": len(samples) * len(levels) * 5}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    workload = Workload(args.checkpoint)
    (args.output / "environment.json").write_text(json.dumps(workload.environment, indent=2), encoding="utf-8")
    with (args.output / "scaling_trials.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for name, (image, prompt) in samples.items():
            for key, level in levels:
                side = level if key == "image_side" else 224
                target = level if key == "prompt_target_tokens" else None
                budget = level if key == "generated_tokens" else 16
                requests = level if key == "dataset_count" else 1
                for trial in range(-2, 5):
                    metrics = measure_trial(workload, image, prompt, side, target, budget, requests)
                    if trial < 0:
                        continue
                    row = {"dataset": name, "parameter": key, "value": level, "trial": trial, **metrics}
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                print(f"{name}: {key}={level}, 5 measured trials", flush=True)


if __name__ == "__main__":
    main()
