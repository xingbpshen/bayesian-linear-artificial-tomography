<h1 align="center">
Bayesian Linear Artificial Tomography
</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.41589"><img src="https://img.shields.io/badge/arXiv-2612.41589-b31b1b.svg" alt="arXiv"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-blue.svg" alt="Python Version"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.5.1-red.svg" alt="PyTorch Version"></a>
</p>

This repository contains the official implementation of the paper:
> __A Reliable Reading of LLMs' Internal Representation of Code Correctness__  
> [Xing Shen](https://xingbpshen.github.io), Jing Hu, Yifan Qin, [Verena Kantere](https://www.verenakantere.com), [Changjian Shui](https://cjshui.github.io)  
> _AAAI-27 Workshop on Multi-Objective and Multi-Task Optimization for Robust AI_, 2027  
> __Paper ([arXiv](https://arxiv.org/abs/2612.41589))__

The appendix can be found [here](./assets/appendix.pdf).

## Overview

Large language models (LLMs) encode information about the correctness of code in their hidden states. The existing reading method extracts a correctness direction at every layer and keeps the single layer that performs best on a small set of labeled tasks, so its result changes with the tasks that happen to be labeled. We propose Bayesian Linear Artificial Tomography (BayesLAT), which fits a Bayesian model to the scores of every layer and combines the layers by Bayesian model averaging. The result is a probability distribution over the candidate implementations of a task. On HumanEval and BigCodeBench with two LLMs, BayesLAT identifies the correct implementation more often than existing methods, is more stable across labeled sets, and leaves fewer errors among its most confident tasks.
<p align="center" style="line-height:0;">
  <img src="./assets/fig.png" alt="fig" width="90%">
</p>

## 1. Setup

Python 3.12:

```bash
git clone https://github.com/xingbpshen/bayesian-linear-artificial-tomography.git
cd bayesian-linear-artificial-tomography/
pip install -r requirements.txt
```

## 2. Data and Models

The benchmark subsets, the ten folds, and the prompt templates come from the [replication package](https://github.com/sanadlab/code-repe) of Ribeiro et al. (2026). Clone it into the repository root, or set `CODE_REPE_DIR` to its location:

```bash
git clone https://github.com/sanadlab/code-repe.git
```

The LLMs are downloaded from Hugging Face. `meta-llama/Llama-3.2-3B-Instruct` is a gated model, so request access and log in first:

```bash
huggingface-cli login
```

Then build the task pool for RQ2 and extract the hidden states once. This is the only step that runs an LLM. It picks CUDA, then Apple MPS, then CPU. We ran it on an Apple M2 Max.

```bash
python src/build_pool.py --bench humaneval
python src/build_pool.py --bench bigcodebench

for m in Qwen/Qwen2.5-Coder-7B-Instruct meta-llama/Llama-3.2-3B-Instruct; do
  for b in humaneval bigcodebench; do
    python src/extract_states.py --model $m --bench $b
  done
done
```

The hidden states are written to `cache/`, or to `BAYESLAT_CACHE_DIR` if it is set, and take several GB per model.

## 3. Run

Run these from the repository root. They read the cached hidden states and finish on a CPU in minutes.

```bash
# RQ1, RQ3, RQ4 (15 fitting and 15 validation tasks per fold)
for m in Qwen/Qwen2.5-Coder-7B-Instruct meta-llama/Llama-3.2-3B-Instruct; do
  python src/run_folds.py --model $m --bench humaneval
  python src/run_folds.py --model $m --bench bigcodebench --train-size 15
done

# Reproduction of SelectLAT with the original BigCodeBench split sizes
python src/run_folds.py --model Qwen/Qwen2.5-Coder-7B-Instruct --bench bigcodebench --methods SelectLAT

# RQ2
python src/run_labeled_size.py --model Qwen/Qwen2.5-Coder-7B-Instruct --bench humaneval
python src/run_labeled_size.py --model Qwen/Qwen2.5-Coder-7B-Instruct --bench bigcodebench

# Tables and figures
python src/make_tables.py                      # Tables 1 to 3, fold counts, reproduction of SelectLAT
python src/plot_labeled_size.py                # Figure 3 (RQ2)
python src/plot_risk_coverage.py               # Figure 4 (RQ4)
```

Results are written to `results/` and figures to `figures/`.

### Run-to-run variation

SelectLAT and SelectLAT+T are deterministic. BayesLAT approximates its predictive integral by Monte Carlo with 256 draws and a fixed seed, but the sign of an eigenvector used by the numpy sampler is not fixed, so repeated runs can differ slightly. In our reruns, the means in Tables 1 to 3 changed by at most 0.1 percentage points for accuracy and AURC and by at most 0.6 percentage points for coverage at 30% risk. In Figure 3, the accuracy on a single split changed by at most 0.8 percentage points, and the means, standard deviations, and worst-split accuracies changed by at most 0.2 percentage points.

## Acknowledgments

This work was supported in part by the Natural Sciences and Engineering Research Council of Canada, in part by the Digital Research Alliance of Canada, and in part by the Faculty of Engineering at the University of Ottawa. We also thank Professor Mehrdad Sabetzadeh for his course, Applications of NLP and ML in Software Engineering, which provided inspiration for this research.

## References

Ribeiro, F., Spiess, C., Devanbu, P., & Nadi, S. (2026). On LLMs' internal representation of code correctness. In _Proceedings of the 2026 IEEE/ACM 48th International Conference on Software Engineering_, 1160–1172.

Zou, A., Phan, L., Chen, S., Campbell, J., Guo, P., Ren, R., Pan, A., Yin, X., Mazeika, M., Dombrowski, A.-K., et al. (2023). Representation engineering: A top-down approach to AI transparency. _arXiv preprint arXiv:2310.01405_.
