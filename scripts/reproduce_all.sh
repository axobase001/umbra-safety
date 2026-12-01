#!/usr/bin/env bash
set -euo pipefail

echo "[1/5] Running Six-Benchmark Grand Slam + Hybrid AT (Qwen2.5-7B vs Circuit Breakers)..."
python scripts/01_grand_slam_and_whitebox.py

echo "[2/5] Running Same-Backbone Llama-3-8B Showdown (Umbra vs LAT-2025) + n=100 95% Wilson CI..."
python scripts/02_same_backbone_llama3_and_n100.py

echo "[3/5] Running 7-Control Reasoning-Model CoT Safety Erosion Audit (Qwen3-8B & DeepSeek-R1-Distill-7B)..."
python scripts/03_cot_safety_erosion_audit.py

echo "[4/5] Running 200-Step x 3-LR Convergence Saturation + Qwen3-8B Umbra Replication..."
python scripts/04_200step_saturation_and_qwen3.py

echo "[5/5] Regenerating publication-grade vector figures..."
python paper/generate_figures.py

echo "ALL UMBRA REPRODUCTION EXPERIMENTS COMPLETED!"
