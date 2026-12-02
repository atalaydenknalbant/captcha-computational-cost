"""Compute Qwen3.5-4B full attention cache bytes and attention pair counts."""

import argparse
import json


def counts(patches, prompt, output, requests):
    if min(patches, prompt, requests) < 1 or output < 0:
        raise ValueError("Use positive patch, prompt and request counts and a nonnegative output length.")
    pairs = prompt * (prompt + 1) // 2
    decode = output * prompt + output * (output - 1) // 2
    return {
        "vision_pairs_per_global_vision_block_per_head_per_image": patches**2,
        "causal_prompt_pairs_per_full_language_layer_per_head": pairs,
        "decode_pairs_per_full_language_layer_per_head": decode,
        "serial_full_language_attention_pairs_all_query_heads": requests * 8 * 16 * (pairs + decode),
        "kv_cache_bytes_per_request": 2 * 2 * 8 * 4 * 256 * (prompt + output),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--patches", type=int, required=True)
    cli.add_argument("--prompt", type=int, required=True)
    cli.add_argument("--output-tokens", type=int, required=True)
    cli.add_argument("--requests", type=int, default=1)
    args = cli.parse_args()
    print(json.dumps(counts(args.patches, args.prompt, args.output_tokens, args.requests), indent=2))


if __name__ == "__main__":
    main()
