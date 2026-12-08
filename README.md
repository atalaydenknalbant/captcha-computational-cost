# Computational cost of visual CAPTCHA recognition and reasoning

We measured the time and GPU memory Qwen3.5-4B uses on MathCaptcha10k and MCA Bench. The Python scripts vary image size, prompt length, response length, and the number of serial requests.

On an RTX 4090 Laptop GPU, increasing the forced response from 16 to 128 tokens raised median runtime from 2.94 to 21.56 seconds on the MathCaptcha validation image. Reducing the image side from 224 to 168 pixels gave 61 correct answers instead of 62 across 64 paired MCA Bench validation images. The smaller images showed no reliable latency advantage.

The Untrained Base condition used the official Qwen3.5-4B weights with no project adapter. It passed 66 of 4,000 MCA Bench items and answered 922 of 1,062 MathCaptcha images correctly. The adapted models achieved 3,349 of 4,000 and 1,057 of 1,062, respectively. MathCaptcha requires both the formula and its integer result to match.

MCA Bench task training took 23.11 hours across 20 tasks, including worker restarts. The MCA Bench study allowed 20 consecutive validation checks without improvement. For 15 tasks we trained for at least 5 epochs, then stopped when a check failed to improve that task's best validation loss. Across all 20 tasks we used 15,065 of the 145,000 updates available at 50 epochs per task. MathCaptcha training took 6.07 hours across 2 training calls, excluding the pause between them.

## Benchmark demo

[![Case 20 of the demo shows the aligned puzzle image and its benchmark result](docs/media/benchmark-demo.jpg)](https://raw.githubusercontent.com/atalaydenknalbant/captcha-computational-cost/main/docs/media/benchmark-demo.mp4)

[Watch or download the 88 second demo](https://raw.githubusercontent.com/atalaydenknalbant/captcha-computational-cost/main/docs/media/benchmark-demo.mp4). It shows 1 addition and 1 subtraction example from MathCaptcha10k and 1 correctly scored test example from each of the 20 MCA Bench tasks. Each example displays measured time and generated tokens. The 3 manipulation animations illustrate the motions on the original puzzle images. Their scores and timing come from the saved offline evaluation.

## Figures from the paper

![Training record counts by task family in MCA Bench and by split in MathCaptcha10k](docs/media/dataset-composition.png)

**Dataset composition.** MCA Bench contributes 20 tasks with 200 validation and 200 test items per task. The MathCaptcha10k panel shows the arithmetic dataset splits used in the study.

![Examples of addition and subtraction from MathCaptcha10k and examples from all 20 MCA Bench tasks](docs/media/dataset-examples.png)

**Benchmark examples.** MathCaptcha10k pairs image transcription with arithmetic. MCA Bench includes localization, visual recognition, manipulation, and text reasoning.

![Runtime scaling with visual patches, input tokens, generated tokens, and serial request count](docs/media/runtime-scaling.png)

**Runtime scaling.** Each point is the median of 5 measured trials at that setting. Error bars span the interquartile range.

![Change in peak allocated GPU memory across visual patch and prompt length settings](docs/media/gpu-memory-scaling.png)

**GPU memory scaling.** The 2 panels show changes in median peak allocation relative to the smallest setting of each sweep.

![Generation times and correct answers for 64 paired validation images at 224 and 168 pixels](docs/media/resolution-ablation.png)

**Image resolution.** On 64 paired MCA Bench validation images, the 224 pixel setting yielded 62 correct answers and the 168 pixel setting yielded 61. The measurements showed no reliable latency advantage at 168 pixels.

## Calculate a memory bound

Run this command from the repository root with Python. It uses the standard library.

```console
python cost_model.py --patches 196 --prompt 321 --output-tokens 64 --requests 8
```

For this example the full attention key and value cache takes **12,615,680 bytes per request**. The calculation uses 8 full attention layers, 4 key and value heads, a head width of 256, and 2 bytes per stored element. The pair counts use causal attention during prompt processing and a growing prefix during decoding. The allocation measured on a GPU also includes weights, activations, and recurrent state.

## Measure inference on a GPU

The study used Python 3.13, CUDA 13.0, PyTorch 2.14.1, and BF16. Install a CUDA build of PyTorch suitable for your device in a virtual environment, then install the GPU dependencies. Use a local Qwen3.5-4B checkpoint or compatible adapter and supply an image and a plain text prompt for each workload. The paths in these commands refer to your own inputs.

```console
python -m pip install -r requirements-gpu.txt
python profile_cost.py --checkpoint models/qwen --sample mca_bench inputs/mca.png inputs/mca.txt --sample mathcaptcha inputs/math.png inputs/math.txt --output measurements
```

The original sweeps used 1 distorted word validation image from MCA Bench and 1 arithmetic validation image from MathCaptcha. Both used the same distilled checkpoint. A run with your own checkpoint and images repeats the measurement procedure. Exact study timings depend on the private checkpoint, the chosen images and prompts, and the device. The source benchmarks and the original model are available from [MCA Bench](https://www.kaggle.com/datasets/luffy798/mca-benchmultimodal-captchas/versions/6), [MathCaptcha10k](https://huggingface.co/datasets/atalaydenknalbant/MathCaptcha10k), and [Qwen](https://huggingface.co/Qwen/Qwen3.5-4B).

`profile_cost.py` varies 1 setting per sweep. The image sides are 112, 168, 224, and 280 pixels. The prompt targets are 128, 256, 512, and 1,024 text tokens before the chat template and image tokens are added. The output lengths are 16, 32, 64, and 128 tokens. The serial workloads contain 1, 2, 4, or 8 requests. Each setting has 2 warmups and 5 measured trials, giving 160 measured trials for 2 images. The CSV records the actual token and patch counts, time in preprocessing and generation, peak GPU allocation, and host memory. Model loading is timed separately.

Use `--dry-run` to inspect the design before loading weights. For a short GPU check, add `--sweep generated_tokens --value 16` and choose a new output directory. Each measured trial is written to `scaling_trials.csv` as it finishes.

## Fit the scaling curves

The analysis runs on a CPU. A complete sweep with 4 sizes and 5 trials at each size is needed for each fit.

```console
python -m pip install -r requirements.txt
python analyze.py --data measurements --scaling-only --output analysis
```

The fit uses the median time at each realized size on logarithmic axes. Each bootstrap draw resamples the 5 trials within each size setting. The script writes the slopes and 95% intervals to `analysis/scaling.json` and the runtime and memory plots to `analysis/figures`. The intervals describe timing variation on the selected inputs.

Plot labels use TeX Gyre Termes 2.004, the same typeface as the manuscript. On the first run, the plotting code caches the regular and bold fonts from CTAN and verifies their checksums. For an offline build, pass `--font-dir` with the directory containing those 2 OTF files. Typst embeds the text in the vector PDF and renders the PNG from the same drawing. The green and reddish purple come from Figure 2 of [Wong's color guide in *Nature Methods*](https://doi.org/10.1038/nmeth.1618).

## Compare image resolutions

`profile_resolution.py` reads a local validation CSV with the columns `sample_id,image,prompt,answer,split`. Set `split` to `validation`. Image paths are relative to the CSV. The script sorts by sample ID and evaluates the same 64 records at 168 pixels, then at 224 pixels. It uses greedy decoding with a limit of 64 new tokens. Answers are compared after whitespace normalization and case folding. The output records correctness, time, generated length, and peak allocation for each pair.

```console
python profile_resolution.py --checkpoint models/word_adapter --validation-csv inputs/validation.csv --output resolution
```

## Account for supervised distillation

The 4B model was distilled on 12,000 annotated trajectories from the [CaptchaArena dataset release](https://huggingface.co/datasets/ZHEN-04/CaptchaArena-Trajectories). Local preprocessing yielded 37,745 supervised turns. The loss was the mean next token cross entropy over the final teacher response. Earlier turns, image tokens, and the user prompt supplied context. The reference implementation, `masked_response_loss` in `distillation_cost.py`, aligns each prediction with the next token and ignores labels marked `-100`.

Each epoch comprised 590 optimizer updates at an effective batch size of 64. The MCA Bench adapters used the weights from epoch 2, when the trainer's cumulative estimate was 2.13 × 10¹⁸ floating point operations. The full 3 epoch run reached 1,770 updates and a trainer estimate of 3.20 × 10¹⁸ operations. Training timers survived for 24 of 26 attempts and recorded 42.05 hours in total. These hours include work repeated after restarts and form a lower bound on active distillation time.

```console
python distillation_cost.py --training-dir runs/distillation/training
```

This command reads the final `result.json`, the `attempt_*/result.json` timers, and epoch end `trainer_state.json` files under `checkpoints`. If `step_timing.jsonl` is present it also reports the number of distinct timed updates and their median duration.

## Rebuild the study summaries

With the original run archive, `export_measurements.py` checks test identities and writes 7 numerical CSV files. Supply the MCA experiment directory, its scored responses, the MathCaptcha run, and the matched Untrained Base evaluation. The export contains aggregate results and performance counters. The archive and the adapted weights are private. If you have the prepared CSV files, start with the second command.

```console
python export_measurements.py --mca-run runs/mca --mca-scores runs/mca_scored --math-run runs/math --base-run runs/base --output evidence
python analyze.py --data evidence --output analysis
```

The full analysis reads `scaling_trials.csv`, `resolution_pairs.csv`, `mca_tasks.csv`, `mca_step_costs.csv`, `mathcaptcha_splits.csv`, `mathcaptcha_test.csv`, and `campaign_stage_costs.csv`. It writes 4 analytical figures, 3 LaTeX table fragments, and `derived_results.json`.

Atalay Denknalbant, Department of Computer Engineering, Bahçeşehir University.
