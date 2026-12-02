"""Measure paired resolution, inference time, and exact match on local validation images."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

from workload import Workload


def normalized(value):
    return " ".join(value.strip().split()).casefold()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--validation-csv", type=Path, required=True,
                     help="CSV with sample_id, image, prompt, answer, split. Image paths are relative to the CSV.")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--limit", type=int, default=64)
    args = cli.parse_args()
    with args.validation_csv.open(newline="", encoding="utf-8-sig") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["sample_id"])
    if not 1 <= args.limit <= len(rows):
        cli.error("The requested number of pairs exceeds the validation set.")
    if len({row["sample_id"] for row in rows}) != len(rows) or any(row["split"] != "validation" for row in rows):
        cli.error("Each row must be a distinct validation example.")
    rows = rows[:args.limit]
    images = [(args.validation_csv.parent / row["image"]).resolve(strict=True) for row in rows]
    args.output.mkdir(parents=True, exist_ok=False)
    workload = Workload(args.checkpoint)
    cuda = workload.torch.cuda
    (args.output / "environment.json").write_text(json.dumps(workload.environment, indent=2), encoding="utf-8")
    pairs = [{"pair": i} for i in range(len(rows))]
    with (args.output / "observations.jsonl").open("x", encoding="utf-8", buffering=1) as observations:
        for side in (168, 224):
            for i, (row, image) in enumerate(zip(rows, images, strict=True)):
                inputs = workload.prepare(image, row["prompt"], side)
                cuda.reset_peak_memory_stats()
                cuda.synchronize()
                start = perf_counter()
                ids = workload.generate(inputs, 64, force_length=False)
                cuda.synchronize()
                elapsed = perf_counter() - start
                raw = workload.processor.tokenizer.decode(ids.tolist(), skip_special_tokens=True)
                correct = normalized(raw.rsplit("</think>", 1)[-1]) == normalized(row["answer"])
                metrics = {"seconds": elapsed, "correct": correct, "generated_tokens": ids.numel(),
                           "gpu_peak_allocated_mib": cuda.max_memory_allocated() / 2**20}
                observations.write(json.dumps({"pair": i, "side": side, **metrics}) + "\n")
                pairs[i].update({f"{key}_{side}": value for key, value in metrics.items()})
            print(f"{side} pixels: {len(rows)} measurements", flush=True)
    with (args.output / "resolution_pairs.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=pairs[0].keys())
        writer.writeheader()
        writer.writerows(pairs)


if __name__ == "__main__":
    main()
