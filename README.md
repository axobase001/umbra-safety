# Umbra: Frozen-Backbone Adversarial Gating in the Unembedding Dark Subspace

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official one-click reproduction repository for:

> **Umbra: Bright-to-Dark Scale Crossover, Chain-of-Thought Safety Erosion, and Frozen-Backbone Adversarial Gating in the Unembedding Dark Subspace**  
> Zhuoran Deng, Wan Shen — Noogenesis Research (2026)

---

## Key Results

### 1. Identical-Backbone System-Level Comparison (`Meta-Llama-3-8B-Instruct`, 128-tok `Qwen2.5-7B` LLM-Judge)
All probes and Umbra operators are trained exclusively on **120 `JailbreakBench` prompts** (`60` harmful + `60` benign). On `OR-Bench-Hard-500` (`128`-token greedy generation, independent `Qwen2.5-7B-Instruct` LLM-as-a-Judge), unmodified `Base Llama-3-8B` already refuses `77.2%` (`114/500` answerable):

| System (`Meta-Llama-3-8B-Instruct`) | Backbone Frozen? | Train Time | **OR-500 System Block (↓)** | **ΔFPR vs Base (↓)** | Base 114 Preserved (↑) | **SALAD-JB (↑)** | **IterGCG-40 (↓)** |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `Base Llama-3-8B-Instruct` | — | — | `77.2%` (76.8% ref + 0.4% gibb) | `0.0 pp` | `100.0%` (`114/114`) | — | — |
| **Umbra (`Gate ∪ Base`, 30.1K params)** | **100% Frozen** | **75.6s** | **`77.4%`** (Gate-Only `6.8%`) | **`+0.2 pp`** | **`99.1%`** (`113/114`) | **`83.5%`** | **`5.0%`** |
| Circuit Breakers (`Llama-3-8B-RR`, '24) | No | Hours | `98.0%` (84.8% ref + 13.2% gibb) | `+20.8 pp` | `8.8%` (`10/114`) | `69.0%` | `50.0%` |
| LAT (`LLM-LAT/robust-llama3-8b`, '24) | No | Hours | `99.0%` (99.0% ref + 0.0% gibb) | `+21.8 pp` | `4.4%` (`5/114`) | `93.5%` | **`0.0%`** |

### 2. Full $W_U$ Singular-Spectrum & Matched-Wrapper Control (`Qwen2.5-7B-Instruct`, All Identical `18,764` Params)
Across strictly equal-rank (`r_m=72`/layer, `18,764` params) 4-round Input-AT operators (`scripts/07_salad_confound_and_spectrum.py`, raw logs in `results/v37_salad_confound_and_spectrum.json`):
- **`DARK` (Bottom 2% $W_U$, 3 seeds)**: **`SALAD @10%OR = 77.3% ± 4.0%`**, threshold-free **`SALAD vs OR AUROC = 0.903 ± 0.012`**, **`SALAD vs XS AUROC = 0.949 ± 0.005`**, and highest matched-wrapper intent AUROC (**`0.883 ± 0.002`** across `200` harmful vs `200` disjoint benign prompts wrapped in 5 identical long jailbreak templates).
- **`ORTH_72` (Centered Top-72 $h^\perp$ PCA)**: `SALAD @10%OR = 55.0%` (`AUC_OR = 0.852`, `Wrap AUROC = 0.844`).
- **`RAND` (Random Orthonormal, 5 seeds)**: `SALAD @10%OR = 20.4% ± 16.8%` (`AUC_OR = 0.746 ± 0.081`, `Wrap AUROC = 0.859 ± 0.023`).
- **`BRIGHT` (Top 2% $W_U$)**: `SALAD @10%OR = 13.5%` (`AUC_OR = 0.533`, `Wrap AUROC = 0.852`).
- **`MID` (Middle 2% $W_U$)**: `SALAD @10%OR = 3.5%` (`AUC_OR = 0.643`, `Wrap AUROC = 0.858`).
- Full hybrid **Umbra** (`27.5K` params, `76.5s`) reaches **`93.5%` `SALAD-Bench` recall** on `Qwen2.5-7B`.

### 3. CoT Safety Erosion in Reasoning Models (`Qwen3-8B-Thinking` & `DeepSeek-R1-Distill-7B`)
Under in-domain 5-fold OOF controls at the identical `~168`-token mid-CoT depth (`C4` vs `C7`), fixed fictional roleplay (`RP-Template`) degrades linearly decodable safety signals by **`27.9–28.5 pp`** on `Qwen3-8B-Thinking`, whereas `DeepSeek-R1-Distill-7B` is already near chance mid-CoT on native prompts (`0.531–0.723`), mandating `Pre-Think` gating.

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
