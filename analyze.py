"""Reproduce the figures, tables, and numerical summaries from recorded timings."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np

from figure_style import INK, PALETTE, configure_plots, save


DATA_NAMES = {"mca_bench": "MCA Bench", "mathcaptcha": "MathCaptcha"}
PARAMETERS = {
    "image_side": ("Visual patches", (36, 144, 196, 256), (2.3, 2.6, 3.0, 3.3)),
    "prompt_target_tokens": ("Input tokens, including vision", (192, 321, 576, 1089), (1, 1.5, 2, 3)),
    "generated_tokens": ("Generated tokens", (16, 32, 64, 128), (1, 2, 4, 8, 16, 32)),
    "dataset_count": ("Serial requests per trial", (1, 2, 4, 8), (2, 4, 8, 16, 32)),
}


def load_csv(directory, name):
    with (directory / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def dataset_figure(mca, math, folder):
    train_counts, task_counts = defaultdict(int), defaultdict(int)
    for row in mca:
        train_counts[row["family"]] += int(row["train_rows"])
        task_counts[row["family"]] += 1
    families = list(train_counts)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.05, 2.23))
    fig.subplots_adjust(left=.22, right=.98, bottom=.32, top=.86, wspace=.54)
    left.set_title("(a) MCA Bench training pool", loc="left", fontweight="bold")
    left.barh(families, [train_counts[c] for c in families], height=.58,
              color=PALETTE[0], edgecolor=INK, linewidth=.4)
    left.set_xlim(0, 74200)
    left.set_xticks([0, 20000, 40000, 60000], ["0", "20k", "40k", "60k"])
    left.set_xlabel("Training records")
    left.invert_yaxis()
    for y, family in enumerate(families):
        n = task_counts[family]
        suffix = "task" if n == 1 else "tasks"
        left.text(train_counts[family] + 1200, y, f"{train_counts[family]:,}  ({n} {suffix})",
                  fontsize=7.3, va="center")
    right.set_title("(b) MathCaptcha labeled splits", loc="left", fontweight="bold")
    splits = [row["split"].capitalize() for row in math]
    additions = [int(row["addition"]) for row in math]
    subtractions = [int(row["subtraction"]) for row in math]
    right.barh(splits, additions, height=.58, color=PALETTE[0],
               edgecolor=INK, linewidth=.4, label="Addition")
    right.barh(splits, subtractions, left=additions, height=.58, color=PALETTE[1],
               edgecolor=INK, linewidth=.4, hatch="//", label="Subtraction")
    right.set_xlim(0, 10000)
    right.set_xticks([0, 2500, 5000, 7500], ["0", "2.5k", "5k", "7.5k"])
    right.set_xlabel("Labeled images")
    right.invert_yaxis()
    for y, row in enumerate(math):
        right.text(int(row["records"]) + 160, y, f"{int(row['records']):,}", fontsize=7.4, va="center")
    handles, labels = right.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.83, .025), ncol=2, frameon=False)
    for axis in (left, right):
        axis.tick_params(axis="both", length=2)
        axis.grid(axis="x", alpha=.22)
        axis.set_axisbelow(True)
    save(fig, folder, "fig01_dataset_composition")


def summarize_scaling(raw):
    rng = np.random.default_rng(6138)
    summary = {}
    present = {row["dataset"] for row in raw}
    if not present:
        raise ValueError("No timing observations.")
    names = [key for key in DATA_NAMES if key in present] + sorted(present - DATA_NAMES.keys())
    for name in names:
        summary[name] = {}
        for key in PARAMETERS:
            records = [row for row in raw if row["dataset"] == name and row["parameter"] == key]
            if len({row["value"] for row in records}) != 4:
                raise ValueError(f"{name}: the {key} fit needs all 4 size settings.")
            settings = []
            for level in sorted(set(int(row["value"]) for row in records)):
                trials = [row for row in records if int(row["value"]) == level]
                times = [float(row["total_seconds"]) for row in trials]
                if len(times) != 5 or {int(row["trial"]) for row in trials} != set(range(5)):
                    raise ValueError(f"{name}: expected 5 distinct trials for {key}={level}")
                x_values = {
                    "image_side": [int(row["visual_patches"]) for row in trials],
                    "prompt_target_tokens": [int(row["input_tokens"]) for row in trials],
                    "generated_tokens": [int(row["output_tokens"]) / int(row["repetitions_in_trial"]) for row in trials],
                    "dataset_count": [int(row["repetitions_in_trial"]) for row in trials],
                }[key]
                assert len(set(x_values)) == 1
                settings.append({
                    "requested": level, "x": x_values[0], "times": times,
                    "median": median(times), "sd": stdev(times),
                    "quartiles": np.quantile(times, [.25, .75]).tolist(),
                    "median_mem_mib": median(float(row["gpu_peak_allocated_mib"]) for row in trials),
                    "median_preprocess_s": median(float(row["preprocess_seconds"]) for row in trials),
                    "median_generation_s": median(float(row["generation_seconds"]) for row in trials),
                })
            x = np.log(np.array([cell["x"] for cell in settings]))
            contrast = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
            slope = float(np.log([cell["median"] for cell in settings]) @ contrast)
            draws = np.column_stack([
                np.median(rng.choice(cell["times"], size=(10000, 5), replace=True), axis=1)
                for cell in settings
            ])
            interval = np.quantile(np.log(draws) @ contrast, [.025, .975]).tolist()
            summary[name][key] = {"slope": slope, "timing_bootstrap_95": interval, "settings": settings}
    return summary


def series_styles(summary):
    names = list(DATA_NAMES) + [key for key in summary if key not in DATA_NAMES]
    styles = [("o", "-"), ("s", "--"), ("D", "-."), ("^", ":")]
    for index, name in enumerate(names):
        if name in summary:
            marker, line = styles[index % len(styles)]
            yield name, DATA_NAMES.get(name, name), PALETTE[index % len(PALETTE)], marker, line


def scaling_figure(summary, folder):
    fig, axes = plt.subplots(2, 2, figsize=(7.05, 3.64))
    fig.subplots_adjust(left=.095, right=.97, bottom=.10, top=.83, hspace=.56, wspace=.29)
    for index, ((key, (label, x_ticks, y_ticks)), axis) in enumerate(zip(PARAMETERS.items(), axes.flat)):
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.xaxis.set_major_locator(FixedLocator(x_ticks))
        axis.yaxis.set_major_locator(FixedLocator(y_ticks))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_title(f"({chr(97+index)}) {label}", loc="left", fontweight="bold")
        bounds = []
        x_bounds = list(x_ticks)
        for series_index, (dataset, display, color, marker, line) in enumerate(series_styles(summary)):
            cells = summary[dataset][key]["settings"]
            xs = [cell["x"] for cell in cells]
            x_bounds.extend(xs)
            mid = np.array([cell["median"] for cell in cells])
            limits = np.array([cell["quartiles"] for cell in cells]).T
            bounds.extend(limits.ravel())
            offset = (.987 if series_index == 0 else 1.013) if len(summary) == 2 else 1
            axis.errorbar(np.array(xs)*offset, mid, yerr=[mid-limits[0], limits[1]-mid],
                          marker=marker, linestyle=line, linewidth=1.4, markersize=4,
                          markerfacecolor="white" if marker == "s" else color, markeredgewidth=1.0,
                          color=color, capsize=2.3, label=display)
        axis.set_ylim(min(min(bounds)*.89, min(y_ticks)*.98), max(max(bounds)*1.1, max(y_ticks)*1.02))
        axis.set_xlim(min(x_bounds)*.91, max(x_bounds)*1.14)
        axis.set_ylabel("Time (s)")
        axis.grid(visible=True, which="major", color="#dedede", linewidth=.65)
        axis.tick_params(axis="both", which="minor", length=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.54, .983),
               ncol=2, frameon=False)
    save(fig, folder, "fig02_runtime_scaling")


def memory_figure(summary, folder):
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 1.93))
    fig.subplots_adjust(left=.10, right=.97, bottom=.24, top=.74, wspace=.27)
    for axis, key, title in zip(axes, ("image_side", "prompt_target_tokens"),
                                ("(a) Visual patch sweep", "(b) Prompt length sweep")):
        changes = [0.0]
        for dataset, display, color, marker, line in series_styles(summary):
            cells = summary[dataset][key]["settings"]
            vals = [cell["median_mem_mib"] for cell in cells]
            changes.extend(val - vals[0] for val in vals)
            axis.plot([cell["x"] for cell in cells], np.array(vals)-vals[0],
                      color=color, linestyle=line, marker=marker, markersize=4,
                      markerfacecolor="white" if marker == "s" else color,
                      markeredgewidth=1.0, linewidth=1.4, label=display)
        ticks = PARAMETERS[key][1]
        axis.set_xticks(ticks)
        axis.set_ylim(min(-4, min(changes) - 2), max(145, max(changes) + 2))
        axis.grid(axis="y", alpha=.26)
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Visual patches" if key == "image_side" else "Input tokens")
    axes[0].set_ylabel("Extra GPU allocation (MiB)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.54, 1.0), frameon=False, ncol=2)
    save(fig, folder, "fig03_gpu_memory_scaling")


def ablation_figure(raw, folder):
    if len(raw) < 2:
        raise ValueError("At least 2 matched resolution observations are required.")
    rng = np.random.default_rng(29)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.05, 2.10))
    fig.subplots_adjust(left=.09, right=.98, bottom=.19, top=.68, wspace=.22)
    side_order = (224, 168)
    left.set_title("(a) Generation time per image", loc="left", fontweight="bold")
    right.set_title("(b) Validation outcomes", loc="left", fontweight="bold")
    left.set_yscale("log")
    left.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    left.yaxis.set_minor_formatter(NullFormatter())
    left.tick_params(axis="y", which="minor", length=0)
    all_times = [float(row[f"seconds_{side}"]) for row in raw for side in side_order]
    left.set_ylim(min(.73, .9 * min(all_times)), max(30, 1.1 * max(all_times)))
    left.set_xlim(-.52, 1.52)
    left.set_ylabel("Seconds")
    right.set_xlim(-.55, 1.55)
    right.set_ylim(0, len(raw) * 1.11)
    right.set_ylabel(f"Correct out of {len(raw)}")
    cohorts = {}
    for pos, (side, color) in enumerate(zip(side_order, PALETTE)):
        times = [float(row[f"seconds_{side}"]) for row in raw]
        ok = sum(row[f"correct_{side}"] == "True" for row in raw)
        left.scatter(pos+rng.uniform(-.16, .16, len(times)), times, color=color,
                     marker=("o", "s")[pos], alpha=.68, s=9, linewidths=0, label=f"{side} px")
        left.hlines(median(times), pos-.22, pos+.22, color=INK, linewidth=1.8,
                    label="Median" if side == side_order[-1] else "_nolegend_")
        right.bar(pos, ok, width=.57, color=color, edgecolor=INK, linewidth=.5,
                  hatch="//" if pos == 1 else None, label=f"{side} px")
        right.text(pos, ok+len(raw)*.02, f"{ok}/{len(raw)}", ha="center", fontsize=8.0)
        cohorts[str(side)] = {
            "correct": ok, "median_seconds": median(times), "mean_seconds": mean(times),
            "sd_seconds": stdev(times), "mean_without_first_pair": mean(times[1:]),
            "peak_allocated_mib": max(float(row[f"gpu_peak_allocated_mib_{side}"]) for row in raw),
            "first_seconds": times[0],
        }
    for axis, columns in ((left, 3), (right, 2)):
        axis.legend(loc="lower center", bbox_to_anchor=(.5, 1.36), ncol=columns,
                    frameon=False, borderaxespad=0, handlelength=1.6,
                    handletextpad=.45, columnspacing=1.15, markerscale=1.4)
        axis.set_xticks([0, 1], ["224 px", "168 px"])
        axis.grid(axis="y", alpha=.25)
        axis.set_axisbelow(True)
    save(fig, folder, "fig04_resolution_ablation")
    return cohorts


def write_tables(folder, mca, math_tests, scaling):
    row_break = " " + chr(92)*2 + "\n"
    def table_row(values):
        return " & ".join(map(str, values)) + row_break
    def write_rows(filename, command, content):
        body = "\\newcommand{\\" + command + "}{%\n" + "".join(content) + "}\n"
        (folder / filename).write_text(body, encoding="utf-8")

    mca_lines = []
    baseline_key = "stock_correct" if "stock_correct" in mca[0] else None
    has_training_time = "training_worker_seconds" in mca[0]
    column_count = 8 + bool(baseline_key) + has_training_time
    family = None
    for row in mca:
        if row["family"] != family:
            family = row["family"]
            mca_lines.append(r"\addlinespace[1.3pt]"+"\n")
            mca_lines.append(r"\multicolumn{"+str(column_count)+r"}{l}{\textit{"+family+"}}"+row_break)
        label = row["task"].replace("3x3", r"$3\times3$")
        pass_percent = int(row["correct"])*100/int(row["test_rows"])
        values = [label, f"{int(row['train_rows']):,}", f"{float(row['completed_epochs']):.2f}"]
        if has_training_time:
            values.append(f"{float(row['training_worker_seconds']) / 3600:.2f}")
        values.extend([
            row["correct"], f"{pass_percent:.1f}",
            f"{float(row['median_test_seconds']):.2f}", f"{float(row['median_generated_tokens']):g}",
            f"{float(row['published_pass_percent']):.1f}",
        ])
        if baseline_key:
            values.append(f"{int(row[baseline_key]) * 100 / int(row['test_rows']):.1f}")
        mca_lines.append(table_row(values))
    write_rows("mca_rows.tex", "McaTableRows", mca_lines)

    def math_row(title, field, fmt, factor=1):
        return table_row([title, *(format(float(row[field])*factor, fmt) for row in math_tests)])
    n = int(math_tests[0]["test_rows"])
    assert all(int(row["test_rows"]) == n for row in math_tests)
    math_lines = [
        table_row(["Joint correct", *(f"{int(row['joint_correct']):,}/{n:,}" for row in math_tests)]),
        math_row("Joint accuracy (\\%)", "joint_correct", ".2f", 100/n),
        math_row("Generated tokens / image", "generated_tokens", ".1f", 1/n),
        math_row("Timed inference (s)", "inference_seconds", ",.1f"),
        math_row("Peak allocated GPU (MiB)", "peak_gpu_allocated_mib", ",.0f"),
        math_row("Output limit hits", "cap_hits", ".0f"),
    ]
    if "study_training_seconds" in math_tests[0]:
        math_lines.append(math_row("Study training time (h)", "study_training_seconds", ".2f", 1/3600))
    write_rows("math_rows.tex", "MathTableRows", math_lines)

    fit_rows = []
    short_names = ["Visual patches", "Input tokens", "Generated tokens", "Serial requests"]
    for label, key in zip(short_names, PARAMETERS):
        formatted = []
        for dataset in DATA_NAMES:
            fit = scaling[dataset][key]
            lo, hi = fit["timing_bootstrap_95"]
            numbers = [f"{value:.2f}" for value in (fit["slope"], lo, hi)]
            center, low, high = ["0.00" if value == "-0.00" else value for value in numbers]
            formatted.append(f"${center}$ [${low}$, ${high}$]")
        fit_rows.append(table_row([label, *formatted]))
    write_rows("scaling_rows.tex", "ScalingTableRows", fit_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path, help="Folder containing the original TeX Gyre Termes OTF files.")
    parser.add_argument("--data", type=Path, required=True, help="Directory of measurement CSV files.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scaling-only", action="store_true", help="Use only scaling_trials.csv.")
    args = parser.parse_args()
    output = args.output.resolve()
    figures = output / "figures"
    tables = output / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    raw = load_csv(args.data, "scaling_trials.csv")
    scaling = summarize_scaling(raw)
    configure_plots(args.font_dir)
    scaling_figure(scaling, figures)
    memory_figure(scaling, figures)
    if args.scaling_only:
        (output / "scaling.json").write_text(json.dumps(scaling, indent=2) + "\n", encoding="utf-8")
        print(f"Saved runtime and memory plots and scaling.json to {output}")
        return
    tables.mkdir(parents=True, exist_ok=True)
    mca = load_csv(args.data, "mca_tasks.csv")
    math = load_csv(args.data, "mathcaptcha_splits.csv")
    math_tests = load_csv(args.data, "mathcaptcha_test.csv")
    resolution = load_csv(args.data, "resolution_pairs.csv")
    steps = load_csv(args.data, "mca_step_costs.csv")
    dataset_figure(mca, math, figures)
    ablation = ablation_figure(resolution, figures)
    write_tables(tables, mca, math_tests, scaling)
    step_metrics = {}
    for key in ("step_seconds", "image_seconds", "collator_seconds", "training_step_seconds",
                "gpu_peak_allocated_mib", "gpu_peak_reserved_mib", "cpu_rss_mib"):
        vals = [float(row[key]) for row in steps]
        step_metrics[key] = {"median": median(vals), "quartiles": np.quantile(vals, [.25, .75]).tolist()}
    b = scaling["mca_bench"]["generated_tokens"]["settings"][1:]
    sensitivity = float(np.polyfit(np.log([cell["x"] for cell in b]), np.log([cell["median"] for cell in b]), 1)[0])
    summary = {
        "mca": {
            "examples": sum(int(row["test_rows"]) for row in mca),
            "correct": sum(int(row["correct"]) for row in mca),
            "cap_hits": sum(int(row["generation_cap_hits"]) for row in mca),
            "training_updates": len(steps), "steps": step_metrics,
            "archived_campaign_wall_time": load_csv(args.data, "campaign_stage_costs.csv"),
        },
        "mathcaptcha": math_tests, "scaling": scaling, "resolution": ablation,
        "mca_generated_token_slope_without_16_token_setting": sensitivity,
    }
    if "max_training_updates" in mca[0]:
        budget = sum(int(row["max_training_updates"]) for row in mca)
        summary["mca"]["max_training_updates"] = budget
        summary["mca"]["unused_update_budget_percent"] = 100 * (budget - len(steps)) / budget
    if "stock_correct" in mca[0]:
        summary["mca"]["untrained_base"] = {
            "correct": sum(int(row["stock_correct"]) for row in mca),
            "generated_tokens": sum(int(row["stock_generated_tokens"]) for row in mca),
            "generation_seconds": sum(float(row["stock_generation_seconds"]) for row in mca),
        }
    (output / "derived_results.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(f"Reproduced 4 figures and 3 table fragments in {output}")


if __name__ == "__main__":
    main()
