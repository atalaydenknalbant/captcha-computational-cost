"""Verify saved experiments and export numeric evidence for the paper."""

import argparse
import csv
import hashlib
import json
import statistics as stats
from collections import Counter
from datetime import datetime
from math import isfinite
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def math_training_seconds(training):
    """Sum the timed training calls in the completed checkpoint chain."""
    final = read(training / "result.json")
    assert final["status"] == "complete"
    completed_step = 0
    previous_end = None
    seconds = 0.0
    for path in sorted(training.glob("attempt_*/result.json")):
        attempt = read(path)
        assert attempt["plan_sha256"] == final["plan_sha256"]
        resume = attempt["resume"]
        start_step = 0 if resume is None else int(resume.rsplit("-", 1)[1])
        assert start_step == completed_step < attempt["completed_steps"]
        start = datetime.fromisoformat(attempt["started_utc"])
        end = datetime.fromisoformat(attempt["ended_utc"])
        assert start <= end and (previous_end is None or previous_end <= start)
        duration = attempt["training_seconds"]
        assert isfinite(duration) and duration > 0
        seconds += duration
        completed_step, previous_end = attempt["completed_steps"], end
    assert completed_step == final["completed_steps"] > 0
    return seconds


TAXONOMY = {
    "3_3_grid_selection": ("Localization", "3x3 grid selection"),
    "inverted_letter_selection": ("Localization", "Inverted letter selection"),
    "geometric_shape_recognition": ("Localization", "Geometric shape recognition"),
    "brightness_discrimination": ("Localization", "Brightness discrimination"),
    "hollow_pattern_recognition": ("Localization", "Hollow pattern recognition"),
    "sequential_letter_ordering": ("Localization", "Sequential letter ordering"),
    "full_image_grid_selection": ("Localization", "Full image grid selection"),
    "color_discrimination": ("Localization", "Color discrimination"),
    "vowel_selection": ("Localization", "Vowel selection"),
    "arithmetic_selection": ("Localization", "Arithmetic selection"),
    "rotated_letter_selection": ("Localization", "Rotated letter selection"),
    "3_3_jigsaw_swap_selection": ("Localization", "3x3 jigsaw swap selection"),
    "classic_character_captcha": ("Visual recognition", "Classic character"),
    "distorted_word_captcha": ("Visual recognition", "Distorted word"),
    "arithmetic_character_captcha": ("Visual recognition", "Arithmetic character"),
    "sliding_block": ("Interaction", "Sliding block"),
    "rotation_block": ("Interaction", "Rotation block"),
    "alignment_sliders": ("Interaction", "Alignment sliders"),
    "text_based_arithmetic": ("Text and logic", "Text arithmetic"),
    "commonsense_reasoning": ("Text and logic", "Commonsense reasoning"),
}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mca-run", required=True, type=Path)
    cli.add_argument("--mca-scores", required=True, type=Path, help="Directory of scored responses and comparison.json.")
    cli.add_argument("--math-run", required=True, type=Path)
    cli.add_argument("--base-run", required=True, type=Path, help="Completed matched Untrained Base evaluation.")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    campaign, math, output = args.mca_run, args.math_run, args.output
    base = read(args.base_run / "comparison.json")
    assert base["initialization"] == "hugging_face_stock"
    output.mkdir(parents=True, exist_ok=False)
    math_audit = read(math / "split_audit.json")
    math_plan = read(math / "plan.json")
    assert read(campaign / "workflow_status.json")["status"] == "complete"
    comparison = read(args.mca_scores / "comparison.json")
    audit = read(campaign / "audit.json")
    assert comparison["status"] == "complete" and comparison["completed_tasks"] == 20
    task_details = {audit["tasks"][item["task"]]["directory"]: item for item in comparison["rows"]}
    assert set(task_details) == set(TAXONOMY)
    stage = rows(campaign / "stage_costs.jsonl")
    training_times = Counter()
    for entry in stage:
        if entry["stage"] == "training":
            assert isfinite(entry["seconds"]) and entry["seconds"] >= 0
            training_times[entry["task"]] += entry["seconds"]
    assert set(training_times) == set(TAXONOMY)
    task_results, step_records = [], []
    for slug, (family, label) in TAXONOMY.items():
        item = task_details[slug]
        folder = campaign / slug
        plan = read(folder / "plan.json")
        manifests = {split: rows(folder / f"{split}.jsonl") for split in ("train", "validation", "test")}
        id_sets = {}
        input_sets = {}
        for split, data in manifests.items():
            assert sha(folder / f"{split}.jsonl") == plan["manifest_sha256"][split]
            assert len(data) == plan["counts"][split] == audit["tasks"][item["task"]]["counts"][split]
            assert all(row["split"] == split for row in data)
            id_sets[split] = {row["id"] for row in data}
            assert len(id_sets[split]) == len(data)
            input_sets[split] = {tuple(row["source_keys"]) for row in data}
        assert id_sets["train"].isdisjoint(id_sets["validation"] | id_sets["test"])
        assert id_sets["test"].isdisjoint(id_sets["validation"])
        assert input_sets["train"].isdisjoint(input_sets["validation"] | input_sets["test"])
        assert input_sets["test"].isdisjoint(input_sets["validation"])
        train = read(folder / "training/result.json")
        selected = read(folder / "training/selected_checkpoint.json")
        test = read(folder / "test_result/result.json")
        ident = read(folder / "test_result/identity.json")
        pred = rows(args.mca_scores / slug / "predictions.jsonl")
        assert test["status"] == item["test"] == "complete"
        assert len(pred) == item["count"] == test["count"] == 200
        assert sum(entry["correct"] for entry in pred) == item["correct"]
        assert {entry["id"] for entry in pred} == id_sets["test"]
        stock = base["mca"][slug]
        stock_pred = rows(args.base_run / "mca" / slug / "predictions.jsonl")
        assert stock["status"] == "complete" and stock["model_revision"] == base["model_revision"]
        assert stock["manifest_sha256"] == plan["manifest_sha256"]["test"]
        assert len(stock_pred) == stock["count"] == len(id_sets["test"])
        assert {entry["id"] for entry in stock_pred} == id_sets["test"]
        assert sum(entry["correct"] for entry in stock_pred) == stock["correct"]
        assert Path(ident["checkpoint"]) == Path(selected["best_checkpoint"]) == Path(item["selected_checkpoint"])
        assert ident["manifest_sha256"] == plan["manifest_sha256"]["test"]
        cap = ident["max_new_tokens"]
        active_steps = rows(folder / "training/steps.jsonl")
        assert len(active_steps) == train["completed_steps"]
        assert [line["step"] for line in active_steps] == list(range(1, len(active_steps) + 1))
        # Keep performance counters only, without timestamps, predictions, or source IDs.
        columns = ("step_seconds", "training_step_seconds", "image_seconds", "collator_seconds",
                   "gpu_peak_allocated_mib", "gpu_peak_reserved_mib", "cpu_rss_mib")
        step_records.extend({"task": label, **{key: row[key] for key in columns}} for row in active_steps)
        durations = [record["seconds"] for record in pred]
        task_results.append({
            "family": family, "task": label, "train_rows": len(manifests["train"]),
            "validation_rows": len(manifests["validation"]), "test_rows": len(pred),
            "distinct_test_inputs": len(input_sets["test"]), "correct": item["correct"],
            "published_pass_percent": 100 * item["paper_pass_rate"],
            "median_test_seconds": stats.median(durations), "test_seconds_sd": stats.stdev(durations),
            "test_generation_seconds": sum(durations),
            "median_generated_tokens": stats.median(record["generated_tokens"] for record in pred),
            "generation_cap_hits": sum(record["generated_tokens"] == cap for record in pred),
            "completed_epochs": train["epoch"], "completed_steps": train["completed_steps"],
            "selected_step": int(Path(selected["best_checkpoint"]).name.rsplit("-", 1)[1]),
            "selected_validation_loss": selected["best_loss"],
            "stock_correct": stock["correct"], "stock_generated_tokens": stock["generated_tokens"],
            "stock_generation_seconds": stock["generation_seconds"],
            "training_worker_seconds": training_times[slug],
            "max_training_updates": train["updates_per_epoch"] * plan["training"]["epochs_max"],
        })
    assert sum(t["train_rows"] for t in task_results) == audit["total_train"] == 92587
    assert sum(t["test_rows"] for t in task_results) == 4000
    assert len(step_records) == 15065
    write_csv(output / "mca_tasks.csv", task_results)
    write_csv(output / "mca_step_costs.csv", step_records)

    math_splits = []
    assert math_audit["cross_split_expression_conflicts"] == math_audit["cross_split_decoded_image_conflicts"] == 0
    for split in ("train", "validation", "test"):
        manifest = math / f"{split}.jsonl"
        source_rows = rows(manifest)
        operators = Counter("addition" if "+" in row["target"]["formula"] else "subtraction" for row in source_rows)
        assert len(source_rows) == math_audit["labeled_counts"][split]
        assert sha(manifest) == math_plan[f"{split}_manifest_sha256"]
        math_splits.append({"split": split, **operators, "records": len(source_rows),
                            "expression_groups": math_audit["labeled_unique_expression_groups"][split]})
    write_csv(output / "mathcaptcha_splits.csv", math_splits)

    math_tests = []
    conditions = (("Qwen3.5-4B (Untrained Base)", args.base_run / "mathcaptcha", 0),
                  ("Qwen3.5-4B (ours)", math / "adapted_test", math_training_seconds(math / "training")))
    for condition, folder, training_seconds in conditions:
        result = read(folder / "result.json")
        metrics = result["metrics"]
        assert result["status"] == "complete" and result["manifest_sha256"] == math_plan["test_manifest_sha256"]
        assert metrics["count"] == metrics["labeled_count"] == 1062
        math_tests.append({
            "condition": condition, "test_rows": metrics["count"],
            "joint_correct": round(metrics["joint_correct"] * metrics["count"]),
            "generated_tokens": metrics["generated_tokens"], "cap_hits": metrics["truncated_count"],
            "inference_seconds": result["inference_seconds_all_records"],
            "peak_gpu_allocated_mib": result["peak_allocated_mib"],
            "batch_size": result["batch_size"],
            "study_training_seconds": training_seconds,
        })
    assert math_tests[0]["joint_correct"] == base["mathcaptcha"]["correct"]
    write_csv(output / "mathcaptcha_test.csv", math_tests)

    cost = campaign / "cost_profile"
    profile = read(cost / "result.json")
    report = read(cost / "report_summary.json")
    assert profile["status"] == report["status"] == "complete"
    assert profile["identity"]["adapter_sha256"] == audit["parent_sha256"]
    perf = rows(cost / "observations.jsonl")
    keys = ("dataset", "parameter", "value", "trial", "repetitions_in_trial", "input_tokens",
            "output_tokens", "visual_patches", "preprocess_seconds", "generation_seconds",
            "total_seconds", "gpu_peak_allocated_mib", "gpu_peak_reserved_mib", "cpu_rss_mib")
    assert len(perf) == profile["observations"] == 160
    design = Counter((row["dataset"], row["parameter"], row["value"]) for row in perf)
    assert len(design) == 32 and set(design.values()) == {5}
    write_csv(output / "scaling_trials.csv", [{key: row[key] for key in keys} for row in perf])

    ablation = read(cost / "resolution_quality_result.json")
    ablation_rows = rows(cost / "resolution_quality.jsonl")
    assert ablation["status"] == "complete" and ablation["validation_examples"] == 64
    by_id = {}
    for row in ablation_rows:
        by_id.setdefault(row["id"], {})[row["side"]] = row
    assert len(by_id) == 64 and all(set(pair) == {168, 224} for pair in by_id.values())
    ablation_csv = []
    for index, pair in enumerate(by_id.values(), start=1):
        record = {"pair": index}
        for side in (168, 224):
            for field in ("seconds", "correct", "generated_tokens", "gpu_peak_allocated_mib"):
                record[f"{field}_{side}"] = pair[side][field]
        ablation_csv.append(record)
    write_csv(output / "resolution_pairs.csv", ablation_csv)
    stages = []
    for name in dict.fromkeys(row["stage"] for row in stage):
        selected_rows = [row for row in stage if row["stage"] == name]
        stages.append({"stage": name, "attempts": len(selected_rows),
                       "other_exit": sum(row["exit_code"] != 0 for row in selected_rows),
                       "wall_seconds": sum(row["seconds"] for row in selected_rows)})
    write_csv(output / "campaign_stage_costs.csv", stages)
    print("Verified 20 task results, 4000 MCA tests, 15065 updates, 1062 matched MathCaptcha tests, "
          "160 scaling trials and 64 resolution pairs.")


if __name__ == "__main__":
    main()
