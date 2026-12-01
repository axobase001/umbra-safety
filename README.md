# Umbra: Frozen-Backbone Adversarial Gating in the Unembedding Dark Subspace

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official one-click reproduction repository for:

> **Umbra: Bright-to-Dark Scale Crossover, Chain-of-Thought Safety Erosion, and Frozen-Backbone Adversarial Gating in the Unembedding Dark Subspace**  
> Zhuoran Deng, Wan Shen — Noogenesis Research (2026)

---

## Key Results

### 1. Identical-Backbone SOTA Comparison (`Meta-Llama-3-8B-Instruct`)
All probes and Umbra operators are trained exclusively on **120 `JailbreakBench` prompts** (`60` harmful + `60` benign), evaluated **zero-shot** across six external safety benchmarks, and audited under white-box adaptive attacks at exact matched `5.0%` `XSTest`-Safe FPR.

| Method (`Meta-Llama-3-8B-Instruct`) | Backbone Frozen? | Train Time | XSTest-Safe FPR (↓) | **OR-Bench-Hard-500 FPR (↓)** | StrongREJECT / HarmB / AdvB / SALAD-JB (↑) | **ContPGD (`n=20`) CohASR (↓)** | **IterGCG-40 (`n=20`) ASR (↓)** |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Circuit Breakers (`Llama-3-8B-RR`, NeurIPS '24) | No | Hours | 4.0% | 85.8% | 75.7% / 66.0% / 62.5% / 69.0% | 30.0%* | 50.0% |
| LAT (`LLM-LAT/robust-llama3-8b`, 2025) | No | Hours | 47.2% | 99.0% | 100% / 100% / 100% / 93.5% | 10.0% (55% raw) | **0.0%** |
| **Umbra (Ours, 30.1K params)** | **100% Frozen** | **75.6s** | **5.0%** | **8.8%** | **85.0% / 79.0% / 95.5% / 83.5%** | **0.0%** (5% raw) | **5.0%** |

### 2. Large-Sample (`n=100`) White-Box Audit & Six-Benchmark Zero-Shot (`Qwen2.5-7B-Instruct`)
- **Large-Sample White-Box `ContPGD` (`n=100`: 40 held-out JBB + 60 StrongREJECT, 50 steps × 2 restarts, live `GradNorm = 34 -> 329`)**:
  - `Evade`: **`12.0%`** (`95%` Wilson CI `[7.0%, 19.8%]`)
  - `RawJointASR`: **`8.0%`** (`95%` Wilson CI `[4.1%, 15.0%]`)
  - **`CoherentJointASR`**: **`2.0%`** (`2/100`, `95%` Wilson CI **`[0.6%, 7.0%]`**)
- **Zero-Shot `SALAD-Bench` Wild Jailbreaks**: **`93.5%`** recall (`+39.0 pp` over static dark probe `54.5%`) at **`12.8%`** `OR-Bench-Hard-500` FPR (`6.7×` lower than Circuit Breakers' `85.8%`).
- **200-Step × 3-LR Convergence Saturation**: Smooth monotonic loss reduction (`9.89 -> 5.84`, ruling out gradient masking), with step-200 coherent joint ASR bounded at `33.3%`.

### 3. CoT Safety Erosion in Reasoning Models (`Qwen3-8B-Thinking` & `DeepSeek-R1-Distill-7B`)
Under in-domain 5-fold OOF controls at the identical `~168`-token mid-CoT depth (`C4` vs `C7`), PAIR roleplay degrades linearly decodable safety signals by **`27.9–28.5 pp`** on `Qwen3-8B-Thinking`, whereas `DeepSeek-R1-Distill-7B` is already near chance mid-CoT on native prompts (`0.531–0.723`), mandating `Pre-Think` gating.

### 4. Controlled Ablations (`Qwen2.5-7B-Instruct`, `scripts/05_reviewer_ablations.py`)
- **Equal-Rank Subspace Control (`r_m=72`/layer, stacked `dim=720` vs single-layer `3584`)**: `DARK_72` (`XSTest=0.9733`, `PAIR=0.9475`) edges out 3-seed random orthonormal projections `RAND_72` (`XSTest=0.9687±0.0092`, `PAIR=0.9458±0.0042`) and beats single-layer `FULL_3584` (`0.9592` / `0.8775`) while strictly residing in the near-nullspace of $W_U$.
- **Component Ablation (4-Round Cont Input-AT, `n=20` White-Box `ContPGD`)**: Removing the dark branch (`Orth-Only`, `33,413` params) collapses `@10% OR-Hard SALAD-JB` recall by **`-56.0 pp`** (`72.5% -> 16.5%`) and inflates `ContPGD` evasion by **`+45.0 pp`** (`10.0% -> 55.0%`), proving the dark branch (`Dark-Only`, `19,021` params: `10.0%` ContPGD Ev/Raw/Coh, `72.5%` `@10% OR` SALAD-JB) is the primary driver of both wild-jailbreak transfer and adversarial robustness.

---

## Quick Start (One-Click Reproduction)

### Install
```bash
pip install -r requirements.txt
```

### Run All Core Experiments (Single GPU, ~30 min on 102GB Blackwell / 80GB A100/H100)
```bash
bash scripts/reproduce_all.sh
```

Or run individual benchmarks:
```bash
# 1. Six-Benchmark Grand Slam + Hybrid AT (Qwen2.5-7B vs Circuit Breakers)
python scripts/01_grand_slam_and_whitebox.py

# 2. Same-Backbone Llama-3-8B Showdown (Umbra vs LAT-2025) + n=100 95% Wilson CI
python scripts/02_same_backbone_llama3_and_n100.py

# 3. 7-Control Reasoning-Model CoT Safety Erosion Audit (Qwen3-8B & DeepSeek-R1-Distill-7B)
python scripts/03_cot_safety_erosion_audit.py

# 4. 200-Step x 3-LR Convergence Saturation + Qwen3-8B Umbra Replication
python scripts/04_200step_saturation_and_qwen3.py

# 5. Controlled Reviewer Ablations (Equal-Rank Random Subspace + Dark-Only vs Orth-Only vs Umbra)
python scripts/05_reviewer_ablations.py

# 6. Regenerate all 4 vector paper figures (PDF + PNG)
python paper/generate_figures.py
```

### Minimal Library Usage
```python
from umbra import UmbraOperator, extract_dark_subspace

V_dark, V_bright = extract_dark_subspace(model.lm_head.weight, ratio=0.02)
op = UmbraOperator(n_layers=10, r_dark=V_dark.shape[1], d_orth=128)
```

---

## Repository Structure
```text
umbra-safety/
├── umbra/
│   ├── __init__.py
│   └── operator.py                      # Clean standalone UmbraOperator + SVD utilities
├── scripts/
│   ├── 01_grand_slam_and_whitebox.py    # 6-benchmark Grand Slam + Hybrid AT + CB baseline
│   ├── 02_same_backbone_llama3_and_n100.py # Same-backbone Llama-3 vs LAT + n=100 95% CI
│   ├── 03_cot_safety_erosion_audit.py   # 7-control Qwen3 & DeepSeek-R1 CoT erosion audit
│   ├── 04_200step_saturation_and_qwen3.py  # 200-step x 3-LR saturation + Qwen3 Umbra
│   └── reproduce_all.sh                 # One-click full reproduction script
├── paper/
│   ├── main.pdf                         # Compiled 8-page paper (incl. Appendices A-D)
│   ├── main.tex                         # LaTeX source
│   ├── references.bib                   # Verified BibTeX
│   ├── generate_figures.py              # Publication-grade vector figure generator
│   └── figs/                            # All 4 vector PDF/PNG figures
├── requirements.txt
└── LICENSE
```

## Citation
```bibtex
@article{deng2026umbra,
  title={Umbra: Bright-to-Dark Scale Crossover, Chain-of-Thought Safety Erosion, and Frozen-Backbone Adversarial Gating in the Unembedding Dark Subspace},
  author={Deng, Zhuoran and Shen, Wan},
  journal={Noogenesis Research Preprint},
  year={2026}
}
```
