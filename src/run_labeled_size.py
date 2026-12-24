"""RQ2: accuracy of SelectLAT and BayesLAT as a function of the labeled set size n.

For each n and each of 50 random splits of the pool (build_pool.py), draw n fitting tasks (their pair) and n
validation tasks (their four-candidate question), and use all remaining tasks of the benchmark as test tasks.

Output: results/labeled_size_<model>_<bench>.json, {n: [{"SelectLAT": acc, "BayesLAT": acc} per split]}
Usage:
  python src/run_labeled_size.py --model Qwen/Qwen2.5-Coder-7B-Instruct --bench humaneval
"""
import argparse
import json

import numpy as np

from bayeslat import bayeslat_predictor, fit_layers
from common import POOL_DIR, RESULTS_DIR, Groups, StateCache, load_token_tags, read_jsonl, short_name
from metrics import metrics
from selectlat import layer_scores, train_selectlat


def run_split(cache, tags, hidden_layers, pairs, questions, fit_ids, val_ids, test_ids):
    fit_recs = [pairs[t] for t in fit_ids]
    val_recs = [questions[t] for t in val_ids]
    test = Groups(cache, [questions[t] for t in test_ids], tags)
    train = Groups(cache, fit_recs, tags) + Groups(cache, val_recs, tags)
    layer, dirs = train_selectlat(cache, tags, fit_recs, val_recs, hidden_layers)
    bayes, _ = bayeslat_predictor(fit_layers(train, hidden_layers, dirs), hidden_layers, dirs)
    return {"SelectLAT": metrics(layer_scores(test, layer, dirs[layer]), test.labels, False)["acc"],
            "BayesLAT": metrics(bayes(test), test.labels, True)["acc"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", required=True, choices=["humaneval", "bigcodebench"])
    ap.add_argument("--sizes", default="5,10,15,20,25")
    ap.add_argument("--repeats", type=int, default=50)
    args = ap.parse_args()

    tags = load_token_tags(args.model)
    cache = StateCache(args.model, args.bench)
    hidden_layers = cache.hidden_layers()
    pool = POOL_DIR / args.bench
    questions = {r["task_id"]: r for r in read_jsonl(pool / "questions.jsonl")}
    pairs = {r["task_id"]: r for r in read_jsonl(pool / "fit_pairs.jsonl")}
    tasks = sorted(questions)

    out = {}
    for n in [int(x) for x in args.sizes.split(",")]:
        rows = []
        for r in range(args.repeats):
            perm = list(np.random.default_rng(1000 * n + r).permutation(tasks))
            rows.append(run_split(cache, tags, hidden_layers, pairs, questions, perm[:n], perm[n:2 * n], perm[2 * n:]))
        out[n] = rows
        print(f"n = {n}: {len(tasks) - 2 * n} test tasks, {args.repeats} splits")
        for m in ("SelectLAT", "BayesLAT"):
            v = 100 * np.array([row[m] for row in rows])
            print(f"  {m:10s} mean {v.mean():5.1f}  std {v.std():4.1f}  min {v.min():5.1f}", flush=True)

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"labeled_size_{short_name(args.model)}_{args.bench}.json"
    path.write_text(json.dumps({str(k): v for k, v in out.items()}, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
