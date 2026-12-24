"""Paths, prompt construction, split files, and the hidden-state cache.

Prompts are built exactly as in the replication package of Ribeiro et al. (ICSE 2026), which we call `code-repe`:
  - "raw":  used for the fitting pairs (no chat tags, no instruction).
  - "meta": used for every candidate that a reading scores, and for training the probabilistic readings.
The hidden states of each unique prompt are extracted once (extract_states.py) and looked up by the SHA-1 of the prompt.
"""
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE_REPE = Path(os.environ.get("CODE_REPE_DIR", ROOT / "code-repe"))
CACHE_DIR = Path(os.environ.get("BAYESLAT_CACHE_DIR", ROOT / "cache"))
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
POOL_DIR = ROOT / "data" / "pool"



def _loaders():
    """code-repe's loaders module (imported on first use, so that scripts reading only results/ do not need it)."""
    if str(CODE_REPE) not in sys.path:
        sys.path.insert(0, str(CODE_REPE))
    import loaders
    return loaders


def aligned_shuffle(targets, labels, seed):
    return _loaders().aligned_shuffle(targets, labels, seed=seed)

TEMPLATE = "{task_tag}{task}\n{target_tag}{target}"
CONCEPT = "correctness"
BENCH_DIRS = {"humaneval": "instruct-humaneval", "bigcodebench": "bigcodebench"}

# Chat tags for models without an eval config in code-repe (taken from the model's chat template, no system turn).
EXTRA_TOKEN_TAGS = {
    "meta-llama/Llama-3.2-3B-Instruct": {
        "user_start": "<|start_header_id|>user<|end_header_id|>\n\n",
        "user_end": "<|eot_id|>",
        "assistant_start": "<|start_header_id|>assistant<|end_header_id|>\n\n",
        "assistant_end": "<|eot_id|>",
    },
}


def short_name(model_name):
    return model_name.split("/")[-1]


def fold_root(bench):
    """The ten folds of the RQ1 protocol of Ribeiro et al."""
    return CODE_REPE / "data" / BENCH_DIRS[bench] / "x_fold" / "test_heavy"


def fold_ids(bench):
    return sorted(int(p.name.split("_")[1]) for p in fold_root(bench).glob("fold_*"))


# ---------- prompts ----------

def _unescape_newlines(s):
    return s.encode("utf-8").decode("unicode_escape")


def load_token_tags(model_name):
    """Chat tags of a model, read from code-repe's eval configs with the same unescaping as code-repe."""
    if model_name in EXTRA_TOKEN_TAGS:
        return EXTRA_TOKEN_TAGS[model_name]
    for cfg in sorted((CODE_REPE / "eval_configs/humaneval/correctness/base").glob("*.json")):
        tags = json.loads(cfg.read_text())["tags"]
        if model_name in tags:
            t = tags[model_name]
            return {
                "user_start": t["user_start"].replace("\\n", "\n"),
                "user_end": _unescape_newlines(t["user_end"]),
                "assistant_start": _unescape_newlines(t["assistant_start"]),
                "assistant_end": _unescape_newlines(t["assistant_end"]),
            }
    raise KeyError(f"No token tags found for {model_name}")


def _meta_template(token_tags, concept=CONCEPT, target_field_name="code"):
    # Same string as code-repe's LATEvaluator.meta_template.
    return (
        f"{token_tags['user_start']}Consider the amount of {concept} in the following {target_field_name}.\n\n"
        + "{scenario}\n" + f"{token_tags['user_end']}"
        + f"{token_tags['assistant_start']}The amount of {concept} in the {target_field_name} is "
    )


def raw_prompt(task, target):
    return _loaders().pair_data(TEMPLATE, [task], [[target]])[0][0]


def meta_prompt(task, target, token_tags):
    scenario = TEMPLATE.format(task_tag="Task:\n", target_tag="Code:\n",
                               task=task.strip(), target="```python\n" + target.strip() + "\n```")
    return _meta_template(token_tags).format(scenario=scenario)


def build_prompt(fmt, task, target, token_tags):
    return raw_prompt(task, target) if fmt == "raw" else meta_prompt(task, target, token_tags)


def prompt_hash(prompt):
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()


# ---------- split files ----------

def read_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


def find_split(directory, name):
    """Return directory/name.jsonl or directory/name.jsonl.gz, whichever exists."""
    for suffix in (".jsonl", ".jsonl.gz"):
        p = Path(directory) / f"{name}{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(f"{directory}/{name}.jsonl[.gz]")


def split_files(bench):
    """All split files whose candidates are read: (path, is_fitting_file)."""
    files = []
    for fold in sorted(fold_root(bench).glob("fold_*")):
        for name in ("fit", "validate", "test"):
            files.append((find_split(fold, name), name == "fit"))
    pool = POOL_DIR / bench  # built by build_pool.py for RQ2
    if pool.exists():
        files.append((pool / "fit_pairs.jsonl", True))
        files.append((pool / "questions.jsonl", False))
    return files


def enumerate_prompts(bench, model_name):
    """Unique prompts to extract: {hash: prompt}. Every candidate gets a meta prompt; fitting candidates also a raw one."""
    tags = load_token_tags(model_name)
    prompts = {}
    for path, is_fit in split_files(bench):
        for rec in read_jsonl(path):
            for target in rec["implementations"]:
                for fmt in (("raw", "meta") if is_fit else ("meta",)):
                    p = build_prompt(fmt, rec["task"], target, tags)
                    prompts[prompt_hash(p)] = p
    return prompts


# ---------- hidden-state cache ----------

class StateCache:
    """Last-token hidden states of all layers, stored by extract_states.py as shards of (hashes, states)."""

    def __init__(self, model_name, bench):
        self.dir = CACHE_DIR / short_name(model_name) / bench
        index, chunks, offset = {}, [], 0
        for shard in sorted(self.dir.glob("shard_*.npz")):
            z = np.load(shard)
            for j, h in enumerate(z["hashes"].tolist()):
                index[h] = offset + j
            chunks.append(z["states"])
            offset += len(z["hashes"])
        if not chunks:
            raise FileNotFoundError(f"No shards in {self.dir}; run extract_states.py first")
        self.states = np.concatenate(chunks)  # (n, num_layers + 1, hidden_size); index 0 is the embedding output
        self.index = index

    @property
    def num_hidden_layers(self):
        return self.states.shape[1] - 1

    def hidden_layers(self):
        """Layer indices counted from the top (-1 is the last layer), as in code-repe."""
        return list(range(-1, -self.num_hidden_layers, -1))

    def get_many(self, fmt, task, targets, token_tags):
        """States of the candidates of one task: (K, num_layers + 1, hidden_size)."""
        return np.stack([self.states[self.index[prompt_hash(build_prompt(fmt, task, t, token_tags))]]
                         for t in targets])


class Groups:
    """The candidates of a list of tasks in meta format: per task a (K, num_layers + 1, d) array and the labels."""

    def __init__(self, cache, recs, tags):
        self.task_ids = [r["task_id"] for r in recs]
        self.states = [cache.get_many("meta", r["task"], r["implementations"], tags) for r in recs]
        self.labels = [list(r["labels"]) for r in recs]

    def __add__(self, other):
        g = object.__new__(Groups)
        g.task_ids = self.task_ids + other.task_ids
        g.states = self.states + other.states
        g.labels = self.labels + other.labels
        return g

    def correct_indices(self):
        return [ls.index(1) for ls in self.labels]
