"""Account for timed training calls, step observations and trainer estimated FLOPs."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def masked_response_loss(logits, labels):
    """Mean next token cross entropy for the supplied final response labels."""
    from torch.nn.functional import cross_entropy

    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("Expected logits [batch, length, vocab] and labels [batch, length].")
    targets = labels[:, 1:]
    if not targets.ne(-100).any().item():
        raise ValueError("No supervised next token.")
    return cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), targets.reshape(-1),
                         ignore_index=-100, reduction="mean")


def summarize(training):
    final = read(training / "result.json")
    attempts = sorted(p for p in training.glob("attempt_*") if p.is_dir())
    records = []
    for attempt in attempts:
        path = attempt / "result.json"
        if path.exists():
            result = read(path)
            if result.get("training_seconds") is not None:
                start = datetime.fromisoformat(result["started_utc"])
                end = datetime.fromisoformat(result["ended_utc"])
                seconds = float(result["training_seconds"])
                if not 0 <= seconds <= (end - start).total_seconds() + 1:
                    raise ValueError(f"Invalid training interval in {attempt.name}")
                records.append((start, end, seconds))
    records.sort()
    if any(a[1] > b[0] for a, b in zip(records, records[1:])):
        raise ValueError("Overlapping attempt intervals would double count time.")
    by_epoch = {}
    for state_path in (training / "checkpoints").glob("checkpoint-*/trainer_state.json"):
        state = read(state_path)
        epoch = float(state["epoch"])
        if epoch.is_integer() and "total_flos" in state:
            by_epoch[str(int(epoch))] = {"optimizer_updates": int(state["global_step"]),
                                         "trainer_estimated_flops": float(state["total_flos"])}
    timing_path = training / "step_timing.jsonl"
    times = {}
    if timing_path.exists():
        for line in timing_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                times[int(row["step"])] = float(row["wall_seconds"])
    return {"completed_updates": final["completed_steps"], "completed_epochs": final["epoch"],
            "trainable_parameters": final["trainable_parameters"],
            "timed_attempts": len(records), "attempt_directories": len(attempts),
            "recorded_training_call_hours": sum(record[2] for record in records) / 3600,
            "distinct_steps_with_timings": len(times),
            "median_seconds_for_timed_steps": median(times.values()) if times else None,
            "epoch_end_states": dict(sorted(by_epoch.items(), key=lambda row: int(row[0])))}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--training-dir", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(summarize(args.training_dir.resolve(strict=True)), indent=2))


if __name__ == "__main__":
    main()
