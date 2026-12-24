"""Extract the last-token hidden states of all layers for every unique prompt of one benchmark.

Usage:
  python src/extract_states.py --model Qwen/Qwen2.5-Coder-7B-Instruct --bench humaneval

Output: cache/<model>/<bench>/shard_XXXXX.npz, each with
  hashes: (n,) SHA-1 of the prompt (common.prompt_hash)
  states: (n, num_layers + 1, hidden_size) float32; index 0 is the embedding output, so negative indices count
          layers from the top as in code-repe (-1 is the last layer).
Prompts already present in a shard are skipped, so an interrupted run can be resumed.
We ran the models in bfloat16 (the default here) because float16 produced non-finite values on our hardware.
"""
import argparse
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import CACHE_DIR, enumerate_prompts, short_name


def load_done(out_dir):
    done = set()
    for shard in sorted(out_dir.glob("shard_*.npz")):
        done.update(np.load(shard)["hashes"].tolist())
    return done


def next_shard_id(out_dir):
    ids = [int(p.stem.split("_")[1]) for p in out_dir.glob("shard_*.npz")]
    return max(ids, default=-1) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", required=True, choices=["humaneval", "bigcodebench"])
    ap.add_argument("--dtype", default=os.environ.get("REPE_DTYPE", "bfloat16"))
    ap.add_argument("--shard-size", type=int, default=64)
    args = ap.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    out_dir = CACHE_DIR / short_name(args.model) / args.bench
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = enumerate_prompts(args.bench, args.model)
    done = load_done(out_dir)
    todo = sorted(((h, p) for h, p in prompts.items() if h not in done), key=lambda hp: -len(hp[1]))
    print(f"{len(prompts)} unique prompts, {len(done)} extracted, {len(todo)} to do", flush=True)
    if not todo:
        return

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype)).to(device).eval()
    # Same tokenizer settings as code-repe; prompts are processed one at a time, so padding never applies.
    use_fast = "LlamaForCausalLM" not in model.config.architectures
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=use_fast, padding_side="left", legacy=False)

    shard_id = next_shard_id(out_dir)
    buf_hashes, buf_states = [], []
    t0 = time.time()
    for i, (h, p) in enumerate(todo, 1):
        inputs = tok(p, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        last = torch.stack([hs[0, -1] for hs in out.hidden_states]).float().cpu().numpy()
        if not np.isfinite(last).all():
            raise RuntimeError(f"Non-finite hidden states for prompt {h}")
        buf_hashes.append(h)
        buf_states.append(last)
        if len(buf_hashes) == args.shard_size or i == len(todo):
            np.savez(out_dir / f"shard_{shard_id:05d}.npz", hashes=np.array(buf_hashes), states=np.stack(buf_states))
            shard_id += 1
            buf_hashes, buf_states = [], []
            rate = (time.time() - t0) / i
            print(f"{i}/{len(todo)} done, {rate:.2f} s/prompt, ETA {rate * (len(todo) - i) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
