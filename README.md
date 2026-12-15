# BTHN — BiologicallyThinkingHumanoidNeurons
An experimental, bio-inspired continual-learning architecture built from scratch in **pure NumPy** (`BTHN96.ipynb`). **BTHN** combines **3D dendritic neurons (`STO_tree`)** into a **multi-neuron synthetic organoid (`STO_organoid`)** with local target-propagation settling, maturity-sharpened receptive fields, stiffness-based consolidation, and demand-driven neurogenesis—learning nonlinear functions sequentially without backpropagation or experience replay.
## Architecture Overview
### 1. `STO_tree` (3D Dendritic Neuron)
A single neuron with a soma bias (`b`), optional polarity (`s ∈ {-1, +1}`), and a 3D dendritic tree:
- **3D Spatial Receptive Fields:** Inputs are anchored at 3D `sources` coordinates; leaf branches read nearby inputs through a cached normalized exponential distance kernel (`exp(-dist / decay)`).
- **Max-Relative Shunting Inhibition:** Leaf inputs are scaled by `(|entry| / max_entry)^shunt` (default `shunt = 2`), suppressing weaker competing channels.
- **Dendritic Nonlinearities:** Leaves apply `tanh(w * entry)` (or linear in organoid mode); internal parent nodes average child outputs and apply the non-monotonic bump `u * exp(0.5 - 0.5 * u^2)`.
- **Local Top-Down Credit Assignment:** Propagates error top-down via secant-slope gain approximations and depth-based splitting (`involvment`) with no backpropagation.
- **Blame-Work Stiffness Consolidation:** Accumulates `|blame * Δw|` into `work` and consolidates it into permanent `stiff`—damping future updates by `1 / (1 + k * stiff)`—once error settles below `settle_tol` or reaches a plateau.
- **Dynamic Structural Growth:** High-blame active leaves (`avg_blame > 0.015`, `|entry| > 0.05`) sprout 2 child branches perturbed in 3D space (capped at 15 branches with a cooldown).
### 2. `STO_organoid` (Multi-Neuron Continual-Learning Pool)
Composes a pool of `STO_tree` hidden neurons and an `STO_tree` readout neuron:
- **ON/OFF Split Channel Encoding:** Splits signed inputs `x` into non-negative ON (`max(0, x)`) and OFF (`max(0, -x)`) channels.
- **Maturity-Sharpened k-WTA Routing:** Computes cosine similarity between each hidden neuron's weight vector and the normalized input `x_hat`, sharpened by `p = 1 + sharp_max * maturity`. Mature neurons (`maturity >= 0.5`) are gated out below `rf_min = 0.22`, and only the top `k_active` eligible neurons fire.
- **Local Settling Ticks:** Runs iterative local inference ticks (`ticks = 8`, `eta_s = 0.15`) using learned feedback weights (`fb`) and stiffness-damped excitability `1 / (1 + alpha * stiff)` to compute local hidden targets without backprop.
- **Receptive-Field Alignment & Maturity:** Active hidden neurons gradually align their weight vectors toward `x_hat` (damped by excitability) and increment `maturity` once their branches accumulate stiffness.
- **Demand-Driven Neurogenesis:** Tracks active-slot shortage (`shortage_ema > 0.35`) and error (`err_ema > 0.15`). When the pool saturates on a novel task, it spawns new `STO_tree` neurons initialized toward `x_hat` and wires them into the readout (up to `max_hidden`, with cooldown).
## Repository Layout
```text
BTHN/
├── BTHN96.ipynb               # Current main notebook (STO_tree, STO_organoid, and full benchmark suite)
├── archive/                   # Earlier prototypes & development log preserved for reference
│   ├── BTHN50_beta.ipynb      # Initial single-neuron STO & early 1D STO_tree prototype
│   ├── BTHN70_beta.ipynb      # Early STO_tree prototype introducing the 2-layer MLP benchmark & growth/gating
│   ├── BTHN82.ipynb           # Single-neuron 3D STO_tree dense overlapping continual-learning benchmark
│   └── BTHN95_2.ipynb         # Full development log & ablations (STO_tree -> STO_organoid v1/v4/v5/v5_2, XOR, 5-seed & signed S-wave tests)
├── LICENSE                    # Hippocratic License v3.0
└── README.md
```
## Quickstart
Only `numpy` and Jupyter (or Google Colab) are required:
```bash
pip install numpy jupyter
jupyter notebook BTHN96.ipynb
```
Notebook structure in `BTHN96.ipynb`:
1. **Cell 1 (`BENCHMARK`)** — Standard 2-layer `tanh` MLP baseline trained with online SGD.
2. **Cell 2 (`STO_tree`)** — Single 3D dendritic neuron implementation.
3. **Cell 3 (`STO_organoid`)** — Multi-neuron organoid with ON/OFF encoding, k-WTA routing, local settling, and neurogenesis.
4. **Cell 4 (`TEST 1`)** — 4-task dense constant-target continual learning (`STO_tree` vs. MLP).
5. **Cell 5 (`TEST 2`)** — 5-task curved pool-saturation test (`Fixed-12` vs. `Neurogenesis 12→20` vs. `MLP-20`) + false-positive spawn check.
6. **Cell 6 (`TEST 3`)** — 5-part stress-test battery (tight 15° rays, 10D distributed patterns, high label noise, wide-angle 2D surfaces, and 3-seed neurogenesis reliability).
## Benchmark Results (`BTHN96.ipynb`)
All sequential tests train task-by-task without replay and report held-out **Mean Absolute Error (MAE)** after the final task (lower is better).
### Single Neuron: 4-Task Dense Constant Benchmark (`TEST 1`, seed 0)
| Model | Task A | Task B | Task C | Task D | Final Mean MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `STO_tree` (Grow) | 0.0920 | 0.0468 | 0.0338 | 0.0402 | **0.0532** |
| `STO_tree` (Static) | 0.0946 | 0.0442 | 0.0391 | 0.0409 | **0.0547** |
| `BENCHMARK` MLP (`hidden=128`) | 0.8426 | 0.1178 | 0.6305 | 0.0013 | 0.3981 |
### Organoid Pool Saturation: 5 Curved Tasks (`TEST 2`, start `n_hidden=12`, `k_active=4`)
| Model | Final Mean MAE | Task Overlap | Final Pool Size | Spawns |
| :--- | :---: | :---: | :---: | :---: |
| `STO_organoid` (Fixed-12) | 0.1792 | 0 | 12 | None (saturated on T3/T4) |
| `STO_organoid` (Neurogenesis) | **0.1274** | **0** | 20 | `12 → 16 → 20` |
| `BENCHMARK` MLP-20 | 0.4779 | — | 20 | — |
- **Zero forgetting on `STO_organoid` (Neurogenesis):** Every task kept its exact post-training MAE (`[0.1037, 0.1179, 0.1358, 0.1556, 0.1240]`) through Task 5.
- **False-positive spawn check (45° vs. 20°, `n_hidden=10`):** Mean MAE **0.1240** (`A = 0.1322 → AA = 0.1322`), `0` spawns triggered when capacity was sufficient.
### Stress-Test Battery (`TEST 3`)
| Test | Setup | `STO_organoid` Mean MAE | Baseline MLP Mean MAE | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Test A** | Tight shared-channel rays (45° vs. 30°, Δθ = 15°) | **0.1197** | 0.3289 (`MLP-10`) | `overlap = 0`, `0` spawns, `A = AA = 0.1151` |
| **Test B** | 10D distributed overlapping signed patterns (3 curved tasks) | **0.1251** | 0.5017 (`MLP-12`) | `overlap = 0`, grew `12 → 16` |
| **Test C** | High label noise (σ = 0.18, clean eval) | **0.1022** | 0.1993 (`MLP-10`) | `overlap = 0`, `0` false spawns, `A = AA = 0.1232` |
| **Test D** | Wide-angle 2D non-separable surfaces (Q1 dome vs. Q3 bowl) | **0.1482** | 0.3100 (`MLP-16`) | Grew `12 → 18`; captures dome shape but trails flat-mean (`~0.123`) |
| **Test E** | 3-seed neurogenesis reliability (4 curved tasks, start `8 → 16`) | **0.1025 – 0.1220** | — | All 3 seeds: `max_drift = +0.0000`, `overlap = 0`, clean `8 → 12 → 16` growth |
## Limitations & Current Caveats
- **Baseline scope:** Benchmarks currently compare against an unregularized online-SGD MLP, not continual-learning baselines such as EWC, SI, LwF, or replay buffers.
- **Wide-angle 2D surfaces (Test D):** Cosine-similarity k-WTA routing works best when tasks occupy distinct directional regions; on broad 72°-wide 2D surfaces, `STO_organoid` avoids catastrophic forgetting (`0.1482` vs. MLP's `0.3100`) but still has higher fitting error than a flat-mean baseline (`~0.123`).
- **Prototype status:** Single-output scalar regression tasks in pure NumPy; multi-output classification and deeper multi-layer organoids are future work.
## License
[![Hippocratic License HL3-CORE](https://img.shields.io/static/v1?label=Hippocratic%20License&message=HL3-CORE&labelColor=5e2751&color=bc8c3d)](https://firstdonoharm.dev/version/3/0/core.html)

Licensed under Hippocratic License Version 3.0. If you build on or get inspired by this architecture, credit is appreciated.
## MENTION:
This READ_ME got created with help of ai.
A fully human made READ_ME will follow in near time.
This repository is in active development.
