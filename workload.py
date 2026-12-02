"""Timing and image preparation shared by the offline GPU experiments."""

from importlib.metadata import version
import os
from pathlib import Path
import platform
from time import perf_counter


class Workload:
    def __init__(self, checkpoint):
        os.environ.setdefault("UNSLOTH_FORCE_VENDORED_FLA", "1")
        os.environ.setdefault("UNSLOTH_DISABLE_DOUBLE_BUFFER", "1")
        os.environ.setdefault("UNSLOTH_BLOCK_CUDAGRAPHS", "0")
        from unsloth import FastVisionModel
        import psutil
        import torch

        self.torch = torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("The profiler needs a CUDA GPU with BF16 support.")
        self.process = psutil.Process()
        if hasattr(self.process, "cpu_affinity"):
            self.process.cpu_affinity(self.process.cpu_affinity()[:8])
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(.88)
        start = perf_counter()
        self.model, self.processor = FastVisionModel.from_pretrained(
            model_name=str(Path(checkpoint).resolve(strict=True)), max_seq_length=32768,
            dtype=torch.bfloat16, load_in_4bit=False, load_in_16bit=True,
            full_finetuning=False, use_gradient_checkpointing=True,
            device_map={"": 0}, trust_remote_code=False,
        )
        FastVisionModel.for_inference(self.model)
        self.model.requires_grad_(False)
        self.environment = {
            "load_seconds": perf_counter() - start, "python": platform.python_version(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0), "unsloth": version("unsloth"),
            "transformers": version("transformers"), "dtype": "bf16",
            "attention": getattr(self.model.config, "text_config", self.model.config)._attn_implementation,
        }

    def prompt_to_length(self, prompt, target):
        while target and len(self.processor.tokenizer.encode(prompt, add_special_tokens=False)) < target:
            prompt += " Reference context."
        return prompt

    def prepare(self, path, prompt, side):
        from PIL import Image

        self.processor.image_processor.size = {"shortest_edge": side * side, "longest_edge": side * side}
        with Image.open(path) as image:
            picture = image.convert("RGB").resize((side, side))
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        rendered = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        return self.processor(text=[rendered], images=[picture], add_special_tokens=False,
                              return_tensors="pt").to("cuda")

    def generate(self, inputs, budget, force_length):
        input_length = int(inputs["input_ids"].shape[1])
        if input_length + budget > 32768:
            raise ValueError("The requested sequence exceeds the study context length.")
        extra = {"min_new_tokens": budget} if force_length else {}
        with self.torch.inference_mode():
            result = self.model.generate(**inputs, max_new_tokens=budget, do_sample=False,
                                         num_beams=1, use_cache=True, **extra)
        return result[0, input_length:]


def measure_trial(workload, image, prompt, side, target, budget, requests):
    cuda = workload.torch.cuda
    prompt = workload.prompt_to_length(prompt, target)
    preprocess = generation = 0.0
    token_count = 0
    cuda.reset_peak_memory_stats()
    for _ in range(requests):
        start = perf_counter()
        inputs = workload.prepare(image, prompt, side)
        cuda.synchronize()
        preprocess += perf_counter() - start
        input_tokens = int(inputs["input_ids"].shape[1])
        patches = int(inputs["image_grid_thw"].prod())
        start = perf_counter()
        tokens = workload.generate(inputs, budget, force_length=True)
        cuda.synchronize()
        generation += perf_counter() - start
        token_count += tokens.numel()
    return {"repetitions_in_trial": requests, "input_tokens": input_tokens, "output_tokens": token_count,
            "visual_patches": patches, "preprocess_seconds": preprocess, "generation_seconds": generation,
            "total_seconds": preprocess + generation,
            "gpu_peak_allocated_mib": cuda.max_memory_allocated() / 2**20,
            "gpu_peak_reserved_mib": cuda.max_memory_reserved() / 2**20,
            "cpu_rss_mib": workload.process.memory_info().rss / 2**20}
