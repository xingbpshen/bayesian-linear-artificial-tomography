"""Print the numbers of Tables 1 to 3 and the fold counts reported in the text, from the files in results/.

Standard deviations are over the ten folds (population standard deviation). A fold counts as a win when BayesLAT is
strictly better and as a tie when both values are equal.
Usage: python src/make_tables.py
"""
import json
import statistics

from common import RESULTS_DIR

SETTINGS = [("HumanEval", "Qwen", "Qwen2.5-Coder-7B-Instruct_humaneval"),
            ("HumanEval", "Llama", "Llama-3.2-3B-Instruct_humaneval"),
            ("BigCodeBench", "Qwen", "Qwen2.5-Coder-7B-Instruct_bigcodebench_n15"),
            ("BigCodeBench", "Llama", "Llama-3.2-3B-Instruct_bigcodebench_n15")]


def load(stem):
    path = RESULTS_DIR / f"folds_{stem}.json"
    return json.loads(path.read_text()) if path.exists() else None


def ms(values, mult, digits):
    return f"{mult * statistics.mean(values):.{digits}f} ± {mult * statistics.pstdev(values):.{digits}f}"


def wins(ours, base, lower_is_better=False):
    sign = -1 if lower_is_better else 1
    better = sum(sign * (a - b) > 0 for a, b in zip(ours, base))
    worse = sum(sign * (a - b) < 0 for a, b in zip(ours, base))
    return f"better on {better}, worse on {worse}, tied on {len(ours) - better - worse} of {len(ours)} folds"


def table1():
    print("Table 1 (RQ1): accuracy (%) and NLL, mean ± std over folds")
    for bench, model, stem in SETTINGS:
        r = load(stem)
        if r is None:
            print(f"  {bench:12s} {model:5s} missing results/folds_{stem}.json")
            continue
        print(f"  {bench:12s} {model:5s} acc SelectLAT {ms(r['SelectLAT|acc'], 100, 1)}  "
              f"BayesLAT {ms(r['BayesLAT|acc'], 100, 1)} | NLL SelectLAT+T {ms(r['SelectLAT+T|nll'], 1, 2)}  "
              f"BayesLAT {ms(r['BayesLAT|nll'], 1, 2)}")
        print(f"  {'':18s} accuracy: {wins(r['BayesLAT|acc'], r['SelectLAT|acc'])}")
        print(f"  {'':18s} NLL:      {wins(r['BayesLAT|nll'], r['SelectLAT+T|nll'], lower_is_better=True)}")


def table2():
    print("\nTable 2 (RQ3, Qwen2.5-Coder-7B-Instruct): accuracy (%) mean ± std and mean NLL")
    for bench, model, stem in SETTINGS:
        r = load(stem)
        if model != "Qwen" or r is None:
            continue
        for method in ("SelectLAT+T", "BayesLAT (single layer)", "BayesLAT"):
            print(f"  {bench:12s} {method:24s} acc {ms(r[method + '|acc'], 100, 1)}  "
                  f"NLL {statistics.mean(r[method + '|nll']):.2f}")


def table3():
    print("\nTable 3 (RQ4): AURC (%) and coverage at 30% risk (%), mean ± std over folds")
    for bench, model, stem in SETTINGS:
        r = load(stem)
        if r is None:
            continue
        for method in ("SelectLAT", "SelectLAT+T", "BayesLAT"):
            print(f"  {bench:12s} {model:5s} {method:12s} AURC {ms(r[method + '|aurc'], 100, 1)}  "
                  f"Cov@30 {ms(r[method + '|cov30'], 100, 1)}")
        for base in ("SelectLAT", "SelectLAT+T"):
            print(f"  {'':18s} AURC vs {base}: {wins(r['BayesLAT|aurc'], r[base + '|aurc'], lower_is_better=True)}")


def reproduction():
    print("\nSelectLAT with the original split sizes (Section 5.3), mean ± std over folds")
    for bench, stem in (("HumanEval", "Qwen2.5-Coder-7B-Instruct_humaneval"),
                        ("BigCodeBench", "Qwen2.5-Coder-7B-Instruct_bigcodebench")):
        r = load(stem)
        if r is not None:
            print(f"  {bench:12s} Qwen  SelectLAT acc {ms(r['SelectLAT|acc'], 100, 1)}")


if __name__ == "__main__":
    table1()
    table2()
    table3()
    reproduction()
