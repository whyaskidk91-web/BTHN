# BTHN — BiologicallyThinkingHumanoidNeurons

An experimental, bio-inspired continual-learning prototype built from scratch in **pure NumPy** (`BTHN96.ipynb` and the minimal patched `BTHN96_fix1.ipynb`). **BTHN** combines dendritic neuron units (`STO_tree`) into a multi-neuron synthetic organoid (`STO_organoid`) with local target-propagation settling, maturity-sharpened receptive fields, stiffness-based consolidation, and demand-driven neurogenesis—learning nonlinear functions sequentially without backpropagation or experience replay.

## Architecture Overview

### 1. `STO_tree` (Dendritic Neuron)
A single neuron with a soma bias (`b`), optional polarity (`s ∈ {-1, +1}`), and a branching dendritic tree anchored in 3D coordinates:
- **3D Spatial Receptive Fields:** Inputs live at 3D `sources` coordinates; leaf branches read nearby inputs through a cached normalized exponential distance kernel (`exp(-dist / decay)`).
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

## What Changed in Fix 1 (`BTHN96_fix1.ipynb`)

Unmodified `BTHN96.ipynb` normalizes `x_enc` to unit length (`x_hat = x_enc / ||x_enc||`) before routing, making it blind to radial magnitude on co-directional inputs. `BTHN96_fix1.ipynb` adds a minimal 4-block patch strictly inside `STO_organoid` (leaving all other cells identical):
1. **Tonic intensity receptor pair (`__init__`, `_encode`):** Appends two smooth norm-encoding channels `[g * s, g * (1 - s)]` where `r = ||x||`, `s = r / (r + 1.0)`, and `g = 0.8 * r`. Because `g` scales with `r`, the ratio `s / (1 - s) = r` survives unit-norm division so co-directional inputs at different radii separate cleanly in receptive-field space.
2. **Per-neuron signed-error mismatch state (`__init__`, `_spawn_neurons`, `learn`):** Tracks local `err_local` and `signed_err_local` on active winners only. Requiring systematic signed bias (`|signed_err_local| > 0.10`) alongside high absolute error (`err_local > 0.22`) on mature winners filters out zero-mean label noise (Test C stays at 0 false spawns).
3. **Orthogonal spawn perturbation (`_spawn_neurons`):** Replaces collinear seeding along `x_hat` with an orthogonalized unit-noise offset (`spread = 0.28` on mismatch spawns, `0.15` on shortage spawns) so new neurons don't collapse onto an already occupied direction.
4. **Mismatch neurogenesis trigger (`learn`):** Adds an `elif` spawn path when `active_count >= k_active`, `mismatch_ema > 0.45`, and `err_ema > 0.22` (cooldown `max(neuro_cool_steps, 600)`).

**Known `mismatch_ema` trade-off:** Setting `mismatch_ema > 0.45` keeps `Test 4` tight (`pool=23`, `0` false spawns on `FP` and `Test C`), while missing the weak-context conflict in stress test `2A` (`overlap=3`, `drift=0.425`). Lowering the threshold toward `0.25` catches `2A` (`MAE=0.1147`, `overlap=0`) at the cost of extra spawning on long curved sequences like `Test 4` (`pool=28`).

## Repository Layout

```text
BTHN/
├── BTHN96.ipynb               # Original unmodified baseline notebook
├── BTHN96_fix1.ipynb          # Minimal Fix 1 patched notebook (4 blocks in STO_organoid)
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
jupyter notebook BTHN96_fix1.ipynb
```

Notebook structure (`BTHN96.ipynb` and `BTHN96_fix1.ipynb` share identical cell order):
1. **Cell 1 (`BENCHMARK`)** — Standard 2-layer `tanh` MLP baseline trained with online SGD.
2. **Cell 2 (`STO_tree`)** — Single dendritic neuron implementation.
3. **Cell 3 (`STO_organoid`)** — Multi-neuron organoid with ON/OFF (+ tonic in `fix1`) encoding, k-WTA routing, local settling, and neurogenesis.
4. **Cell 4 (`TEST 1`)** — 4-task dense constant-target continual learning (`STO_tree` vs. MLP).
5. **Cell 5 (`TEST 2`)** — 5-task curved pool-saturation test (`Test 4`: `Fixed-12` vs. `Neurogenesis`) + false-positive spawn check (`45° vs. 20°`).
6. **Cell 6 (`TEST 3`)** — 5-part stress-test battery (`Test A`–`Test E`).

## Benchmark Results

All sequential tests train task-by-task without replay and report held-out **MAE** after the final task (lower is better), **Skill** (`1 - MAE / MeanMAE`, higher is better; `0.0` equals a flat-mean predictor trained on `Y[:400]` and evaluated on `Y[400:500]`), **Max Drift** (`max(final - init)`), **Overlap** (shared winners between task probes), and **Final Pool Size**.

Two simple frozen cosine-routed local baselines (`DumbCosBank`: top-1 frozen cosine prototype router + 1-unit online linear delta-rule readout per slot, no replay) are included for apples-to-apples comparison—once with unmodified ON/OFF encoding (`DumbCos-ON/OFF`) and once with Fix 1's tonic encoding (`DumbCos-Tonic`).

### Single Neuron: 4-Task Dense Constant Benchmark (`TEST 1`, seed 0)

| Model | Task A | Task B | Task C | Task D | Final Mean MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `STO_tree` (Grow) | 0.0920 | 0.0468 | 0.0338 | 0.0402 | **0.0532** |
| `STO_tree` (Static) | 0.0946 | 0.0442 | 0.0391 | 0.0409 | **0.0547** |
| `BENCHMARK` MLP (`hidden=128`) | 0.8416 | 0.1175 | 0.6303 | 0.0013 | 0.3977 |

### `STO_organoid` Benchmarks: `MAE | Skill` Comparison

| Task | `MeanMAE` (flat mean) | `BTHN96` (unmod.) | `BTHN96_fix1` (Fix 1) | `DumbCos-ON/OFF` | `DumbCos-Tonic` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Test 4** (5 curved tasks, start 12) | 0.1872 | 0.1274 (`+0.281`) | **0.1240 (`+0.317`)** | 0.1577 (`+0.108`) | 0.1546 (`+0.130`) |
| **FP Check** (45° vs. 20°, start 10) | 0.1324 | 0.1240 (`+0.064`) | **0.0886 (`+0.326`)** | 0.1318 (`+0.005`) | 0.1285 (`+0.030`) |
| **Test A** (45° vs. 30°, Δθ = 15°) | 0.1360 | 0.1197 (`+0.118`) | 0.1037 (`+0.232`) | 0.1405 (`-0.032`) | **0.0853 (`+0.346`)** |
| **Test B** (10D signed patterns, 3 tasks) | 0.1900 | 0.1247 (`+0.289`) | **0.1194 (`+0.327`)** | 0.1471 (`+0.150`) | 0.1447 (`+0.168`) |
| **Test C** (noise σ = 0.18, clean eval) | 0.1322 | 0.1022 (`+0.228`) | **0.0782 (`+0.408`)** | 0.1284 (`+0.028`) | 0.1234 (`+0.066`) |
| **Test D** (Q1 dome vs. Q3 bowl) | 0.1348 | 0.1297 (`+0.037`) | 0.1195 (`+0.114`) | 0.1137 (`+0.157`) | **0.1068 (`+0.208`)** |
| **Test E** (3-seed mean range, start 8) | 0.2108 | 0.1025–0.1220 | **0.1017–0.1077 (`+0.448` to `+0.491`)** | 0.1519 (`+0.192`) | 0.1502 (`+0.205`) |
| **Stress 1B** (co-dir. radial shells) | 0.1198 | 0.2359 (`-0.923`) | **0.0949 (`+0.200`)** | 0.3452 (`-1.794`) | 0.1219 (`-0.019`) |
| **Stress 2A** (low-amp context) | 0.1112 | 0.3998 (`-2.654`) | 0.3122 (`-1.846`) | 0.1114 (`-0.002`) | **0.1091 (`+0.019`)** |

*Note on **Test 3D (Q1 Dome vs. Q3 Bowl)**: Earlier wording described this as a directionally overlapping test. Measuring the exact Test D arrays directly after ON/OFF encoding gives **`max cos = 0.0000`, `mean cos = 0.0000`**, because positive `(+, +)` inputs occupy the ON channels while negative `(-, -)` inputs occupy the disjoint OFF channels. Test D therefore tests **wide-angle 2D surface fitting**, not directional collision.*

*Unmodified `BENCHMARK` MLP reference (no replay/regularization): `Test 4` (`MLP-20`) `0.4779`, `Test A` (`MLP-10`) `0.3289`, `Test B` (`MLP-12`) `0.5017`, `Test C` (`MLP-10`) `0.1993`, `Test D` (`MLP-16`) `0.3100`.*

### Retention, Routing & Capacity Details (`Max Drift / Overlap / Final Pool or Slots`)

| Task | `BTHN96` (unmod.) | `BTHN96_fix1` (Fix 1) | `DumbCos-ON/OFF` | `DumbCos-Tonic` |
| :--- | :---: | :---: | :---: | :---: |
| **Test 4** | `+0.0000 / 0 / 20` | `+0.0000 / 0 / 23` | `+0.0000 / 0 / 5` | `+0.0000 / 0 / 5` |
| **FP Check** | `+0.0000 / 0 / 10` | `+0.0000 / 0 / 10` | `+0.0000 / 0 / 2` | `+0.0000 / 0 / 2` |
| **Test A** | `+0.0000 / 0 / 10` | `+0.0524 / 0 / 10` | `+0.0000 / 0 / 2` | `+0.0000 / 0 / 3` |
| **Test B** | `+0.0000 / 0 / 16` | `+0.0000 / 0 / 19` | `+0.0000 / 0 / 3` | `+0.0000 / 0 / 3` |
| **Test C** | `+0.0000 / 0 / 10` | `+0.0000 / 0 / 10` | `+0.0000 / 0 / 2` | `+0.0000 / 0 / 2` |
| **Test D** | `+0.0156 / 0 / 14` | `+0.0000 / 0 / 16` | `+0.0000 / 0 / 5` | `+0.0000 / 0 / 4` |
| **Stress 1B** | `+0.2435 / 4 / 10` | **`+0.0000 / 0 / 10`** | `+0.4467 / 1 / 1` | `+0.0000 / 0 / 2` |
| **Stress 2A** | `+0.6462 / 3 / 10` | `+0.4250 / 3 / 14` | `+0.0000 / 0 / 2` | `+0.0000 / 0 / 2` |

### `BTHN96_fix1` Multi-Seed Neurogenesis (`Test E`, 4 curved tasks, start `n_hidden=8`, `k_active=4`)

| Seed | Final Task MAEs `[A, B, C, D]` | Mean MAE | Mean Skill | Max Drift | Overlap | Pool | Spawns |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `[0.0750, 0.1006, 0.1312, 0.1242]` | 0.1077 | `+0.4492` | `+0.0000` | 0 | 19 | 3 |
| **1** | `[0.0856, 0.0704, 0.1315, 0.1192]` | 0.1017 | `+0.4906` | `+0.0000` | 0 | 16 | 2 |
| **2** | `[0.0936, 0.0870, 0.1280, 0.1192]` | 0.1070 | `+0.4475` | `+0.0000` | 0 | 18 | 3 |

## Current Limitations & Roadmap

- **3D geometry is currently layout-only:** In `STO_organoid`, hidden neurons sit on an integer grid (`[j % 4, j // 4, 1.0]`, minimum pairwise distance `1.0`). With `decay = 0.1`, `exp(-1.0 / 0.1) ≈ 4.5e-5`, so neurons are effectively isolated from spatial neighbors. Adding naive distance-dependent lateral inhibition during training hurt performance in ablations (`T4` regressed from `0.1240` to `0.1906`); a genuinely functional 3D coupling rule remains open work.
- **Single-layer `STO_organoid`:** Current experiments use one hidden pool plus readout. Deeper multi-layer organoid composition (Step 6a) is pending.
- **Hardcoded step clocks & cooldowns:** `STO_tree` (`steps > 2000`, `steps >= 8000`, `lock_at = steps + 300`, `cool = 395`) and `STO_organoid` (`neuro_cool_steps = 400` / `600`) still use fixed step-count timers. Replacing these with purely local metaplasticity/activity-driven gates is pending.
- **Subtle conflicts & true overlapping Q1 vs. Q1:** With `mismatch_ema > 0.45`, `BTHN96_fix1` does not split subtle low-amplitude context shifts (`2A`: `0.3122`), and two conflicting functions on the *exact same* Q1 input region (identical direction and identical tonic radius) remain unresolvable without an external context signal.
- **Evaluation coverage:** Multi-seed sweeps are currently only on `Test E` (3 seeds). Broader multi-seed runs, FLOPs-matched baselines, and non-stationary streaming benchmarks without sharp task boundaries are still to do.
- **Relation to prior art:** `BTHN` is an exploratory pure-NumPy sandbox rather than a claimed state-of-the-art method; its core mechanisms sit adjacent to well-established ideas in **GWR / ART** (competitive prototype growth and vigilance-gated allocation), **Synaptic Intelligence (SI)** (online path-integral/work-based stiffness consolidation), and **dendritic gating / context-dependent routing** literature.

## License

[Hippocratic License HL3-CORE](https://www.google.com/search?q=https%3A%2F%2Ffirstdonoharm.dev%2Fversion%2F3%2F0%2Fcore.html)

Licensed under Hippocratic License Version 3.0. If you build on or get inspired by this architecture, credit is appreciated.

## Notes

This repository is in active development. The README was drafted with AI assistance from verified pure-NumPy benchmark runs and will continue to be updated as experiments evolve.
