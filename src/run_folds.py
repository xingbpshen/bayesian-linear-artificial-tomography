"""RQ1, RQ3, and RQ4: all readings on the ten folds of one benchmark with one model.

In every fold, SelectLAT is fitted on the fitting pairs and selects its layer on the validation tasks. SelectLAT+T,
BayesLAT (single layer), and BayesLAT use the same directions and are trained on the fitting and validation tasks.
All readings are evaluated on the fold's test tasks.

Output:
  results/folds_<model>_<bench><tag>.json    per-fold metrics, {"<method>|<metric>": [value per fold]}
  results/outputs_<model>_<bench><tag>.json  per-task outputs and labels of every fold (for the risk-coverage figure)
<tag> is "_n<size>" when --train-size is given.

Usage:
  python src/run_folds.py --model Qwen/Qwen2.5-Coder-7B-Instruct --bench humaneval
  python src/run_folds.py --model Qwen/Qwen2.5-Coder-7B-Instruct --bench bigcodebench --train-size 15
"""
import argparse
import json
import random
import statistics
from collections import defaultdict

import numpy as np

from bayeslat import bayeslat_predictor, fit_layers, selectlat_t_predictor
from common import (RESULTS_DIR, Groups, StateCache, find_split, fold_ids, fold_root, load_token_tags, read_jsonl,
                    short_name)
from metrics import metrics
from selectlat import layer_scores, train_selectlat

METHODS = ("SelectLAT", "SelectLAT+T", "BayesLAT (single layer)", "BayesLAT")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", required=True, choices=["humaneval", "bigcodebench"])
    ap.add_argument("--folds", default="all", help="Comma-separated fold ids, or 'all'.")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--train-size", type=int, default=None,
                    help="Subsample the fitting and validation tasks of each fold to this many (seed = fold index).")
    args = ap.parse_args()
    methods = args.methods.split(",")

    tags = load_token_tags(args.model)
    cache = StateCache(args.model, args.bench)
    hidden_layers = cache.hidden_layers()
    folds = fold_ids(args.bench) if args.folds == "all" else [int(f) for f in args.folds.split(",")]

    res = defaultdict(list)    # "method|metric" -> list over folds
    dump = defaultdict(list)   # "method" -> per-fold outputs and labels
    for k in folds:
        split = {n: read_jsonl(find_split(fold_root(args.bench) / f"fold_{k}", n)) for n in ("fit", "validate", "test")}
        if args.train_size is not None:
            for n in ("fit", "validate"):
                split[n] = random.Random(k).sample(split[n], min(args.train_size, len(split[n])))
        test = Groups(cache, split["test"], tags)
        train = Groups(cache, split["fit"] + split["validate"], tags)
        layer, dirs = train_selectlat(cache, tags, split["fit"], split["validate"], hidden_layers)

        fits = {}  # per-layer fits shared by BayesLAT and BayesLAT (single layer)

        def layer_fits():
            if "f" not in fits:
                fits["f"] = fit_layers(train, hidden_layers, dirs)
            return fits["f"]

        builders = {  # (predict function, outputs are probabilities)
            "SelectLAT": lambda: (lambda g: layer_scores(g, layer, dirs[layer]), False),
            "SelectLAT+T": lambda: (selectlat_t_predictor(train, layer, dirs[layer]), True),
            "BayesLAT (single layer)": lambda: (bayeslat_predictor(layer_fits(), hidden_layers, dirs,
                                                                   single_layer=True)[0], True),
            "BayesLAT": lambda: (bayeslat_predictor(layer_fits(), hidden_layers, dirs)[0], True),
        }
        line = []
        for method in methods:
            predict, prob = builders[method]()
            outputs = predict(test)
            for metric, v in metrics(outputs, test.labels, prob).items():
                res[f"{method}|{metric}"].append(v)
            dump[method].append({"fold": k, "outputs": [np.asarray(o, dtype=float).tolist() for o in outputs],
                                 "labels": test.labels})
            line.append(f"{method} {100 * res[f'{method}|acc'][-1]:.1f}")
        print(f"fold {k}: SelectLAT layer {layer}; accuracy " + ", ".join(line), flush=True)

    print("\nmean ± std over folds")
    for method in methods:
        cells = []
        for metric, mult in (("acc", 100), ("nll", 1), ("aurc", 100), ("cov30", 100)):
            v = res.get(f"{method}|{metric}")
            if v:
                cells.append(f"{metric} {mult * statistics.mean(v):.2f} ± {mult * statistics.pstdev(v):.2f}")
        print(f"  {method:24s} " + "  ".join(cells))

    tag = "" if args.train_size is None else f"_n{args.train_size}"
    RESULTS_DIR.mkdir(exist_ok=True)
    stem = f"{short_name(args.model)}_{args.bench}{tag}"
    (RESULTS_DIR / f"folds_{stem}.json").write_text(json.dumps(res, indent=1))
    (RESULTS_DIR / f"outputs_{stem}.json").write_text(json.dumps(dump))
    print("saved", RESULTS_DIR / f"folds_{stem}.json")


if __name__ == "__main__":
    main()
