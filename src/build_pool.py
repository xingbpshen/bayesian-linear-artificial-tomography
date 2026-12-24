"""Build the task pool of RQ2 from the ten folds of one benchmark.

For every task we store its four-candidate question (as in the folds' validation and test files) and one fitting pair
(the correct implementation and one incorrect implementation): the pair from the first fold whose fitting file
contains the task, otherwise the correct implementation and an incorrect candidate chosen with a seed derived from
the task id. RQ2 then draws fitting tasks (their pair), validation tasks, and test tasks (their question) at random.

Output: data/pool/<bench>/questions.jsonl and data/pool/<bench>/fit_pairs.jsonl
Usage:
  python src/build_pool.py --bench humaneval
"""
import argparse
import hashlib
import json
import random

from common import POOL_DIR, find_split, fold_root, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["humaneval", "bigcodebench"])
    args = ap.parse_args()
    root = fold_root(args.bench)

    questions, pairs, conflicts = {}, {}, 0
    for k in range(10):
        for name in ("fit", "validate", "test"):
            for r in read_jsonl(find_split(root / f"fold_{k}", name)):
                if name == "fit":
                    pairs.setdefault(r["task_id"], r)
                elif r["task_id"] in questions:
                    conflicts += sorted(questions[r["task_id"]]["implementations"]) != sorted(r["implementations"])
                else:
                    questions[r["task_id"]] = r
    print(f"{len(questions)} questions, {len(pairs)} tasks with a fitting pair in some fold, "
          f"{conflicts} conflicting questions")

    out_pairs = []
    for tid, q in sorted(questions.items()):
        if tid in pairs:
            out_pairs.append(pairs[tid])
            continue
        rng = random.Random(int(hashlib.sha1(tid.encode()).hexdigest(), 16) % 2 ** 32)
        y = q["labels"].index(1)
        wrong = rng.choice([c for c, l in zip(q["implementations"], q["labels"]) if l == 0])
        out_pairs.append({"task_id": tid, "task": q["task"], "implementations": [q["implementations"][y], wrong],
                          "labels": [1, 0]})

    out = POOL_DIR / args.bench
    out.mkdir(parents=True, exist_ok=True)
    for fname, recs in (("questions.jsonl", list(questions.values())), ("fit_pairs.jsonl", out_pairs)):
        with open(out / fname, "w") as f:
            for r in sorted(recs, key=lambda r: r["task_id"]):
                f.write(json.dumps(r) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
