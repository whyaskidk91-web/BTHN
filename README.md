# STO_tree (3D Dendritic Continual-Learning Neuron)

> **Status: Active Development (Early Research Prototype)**  
> This repository documents an experimental, single-neuron architecture built from scratch in pure NumPy. APIs, update rules, and benchmarks are actively evolving and have not yet been scaled to multi-neuron networks or standard ML benchmarks.
> This repository includes multiple files, here is the chronological order:
> - BTHN_y5
> - BTHN_y7
> - BTHN82(current file being in following described)


## Overview

`STO_tree` is a backpropagation-free, single-neuron model inspired by biological dendritic trees. Instead of a flat weight vector, a single neuron maintains a dynamic branching tree embedded in 3D space. Inputs are anchored to 3D spatial coordinates, and branches read from nearby sources using distance-based receptive fields.

The current prototype investigates whether **spatial specialization**, **lateral shunting inhibition**, **local synaptic consolidation**, and **structural branching** allow a single neuron to learn non-linear functions (XOR) and retain sequential tasks without replay or backpropagation.

---

## Architecture & Learning Mechanisms

All components are implemented in `STO_tree` (NumPy only):

* **3D Spatial Receptive Fields:** Input channels are placed at 3D coordinates (`sources`). Each leaf branch computes a cached exponential distance kernel (`exp(-dist / decay)`, normalized) to read a weighted combination of nearby inputs.
* **Max-Relative Shunting Inhibition:** Before firing, each leaf's input is scaled by `(|entry| / max_entry)^shunt` (default `shunt = 2`). Strongly driven pathways pass near full strength while weaker background channels are suppressed.
* **Dendritic Nonlinearities:** Leaf nodes apply `tanh(w * entry)`. Internal parent nodes average their children's outputs and apply a non-monotonic bump activation, `u * exp(0.5 - 0.5 * u^2)`, allowing a single neuron to separate non-linearly separable inputs like XOR.
* **Local Top-Down Credit Assignment (No Backprop):** Soma error is converted to a top-down signal using secant-slope gain approximations (`exit / entry` on tips, secant from peak on parent bumps) and split across branches by depth (`involvement`).
* **Blame-Work Stiffness Consolidation:** Each branch accumulates local work (`|blame * Δw|`) while learning. Only when both the running error and current-step error drop below `0.15` is accumulated work transferred into permanent stiffness (`stiff`), damping future updates by `1 / (1 + k * stiff)`.
* **Soma Bias & Polarity Locking:** Shared soma bias (`b`) and output polarity (`s ∈ {-1, +1}`) lock 300 steps after the initial task settles (`err_avg < 0.15` or step `8000`), preventing new tasks from shifting the shared baseline.
* **Dynamic Structural Growth:** Leaf branches experiencing sustained active blame (`avg_blame > 0.015`, gated by `|entry| > 0.05`) sprout two child branches perturbed in 3D space (`N(0, 0.1)`), capped at 15 branches with a cooldown period.

---

## Current Benchmarks

All continual-learning evaluations train sequentially on **Task A** (30 epochs × 400 samples) followed by **Task B** (30 epochs × 400 samples), with no replay of Task A during Task B. Errors are reported as Mean Absolute Error (MAE) on 100 held-out test samples per task:
* **A:** Task A MAE immediately after training Task A
* **B:** Task B MAE immediately after training Task B
* **AA:** Task A MAE re-evaluated *after* training Task B (retention)

### 1. Dense Overlapping 2-Task Benchmark (10 Target Pairs × 20 Seeds)

Both input channels remain active (non-zero) on every sample to eliminate free zero-padding isolation:
* **Task A inputs:** `[weak, strong]` where `weak ~ U(0.08, 0.20)` and `strong ~ U(0.35, 0.60)`
* **Task B inputs:** `[strong, weak]`
* **Targets:** 10 random constant-target pairs `(a, b) ∈ [-0.5, 0.5]` with `|a - b| > 0.15`
* **Metric:** Combined post-training error `(B + AA) / 2` compared against a vanilla 2-layer `tanh` MLP (`hidden = 4`, standard SGD, `lr = 0.1`).

| Metric (MLP Error / `STO_tree` Error) | Result |
| :--- | :--- |
| **Pairs won (`ratio > 1.0`)** | **10 / 10** |
| **Mean improvement ratio** | **6.18x** |
| **Median improvement ratio** | **6.60x** |
| **Range (min – max)** | **2.10x – 7.84x** |

### 2. Detailed 10-Seed Comparison (Dense `a = 0.1`, `b = -0.45`) & XOR

| Model | Task A MAE | Task B MAE | Task AA MAE (Retention) | XOR (10 seeds) |
| :--- | :---: | :---: | :---: | :---: |
| **`STO_tree` (Grow)** | `0.0371` | `0.0232` | **`0.0478`** | **10 / 10** |
| **`STO_tree` (Static)** | `0.0371` | `0.0517` | `0.0488` | **10 / 10** |
| **Vanilla MLP (`h=4`, SGD)** | **`0.0020`** | **`0.0008`** | `0.5458` | **10 / 10** |
| **Vanilla MLP (`h=2`, SGD)** | `0.0024` | `0.0011` | `0.5481` | 9 / 10 |

* **Effect of growth:** Enabling dynamic branching reduced Task B error by more than half (`0.0517` → `0.0232`) with negligible impact on Task A retention (`0.0488` → `0.0478`).
* **XOR setup note:** `STO_tree` is initialized with 1 root pre-branched into 2 tips at `[0,0,0]` and `[1,0,0]` (`lr = 1.0`, 2000 epochs); MLP baselines use `lr = 0.05` for 2000 epochs.

---

## Limitations & Known Caveats

To keep these results in proper context:

1. **Vanilla SGD baseline only:** `STO_tree` has only been benchmarked against an unregularized SGD MLP. It has **not** yet been compared against established continual-learning methods (e.g., EWC, Synaptic Intelligence, LwF, or experience replay).
2. **Toy task structure:** Current continual-learning tests use two sequential tasks with **constant scalar targets** (`y = a`, `y = b`). Performance on non-linear target functions (`y = f(x)`), classification datasets, and longer task chains (`A → B → C → ...`) is not yet verified.
3. **Single-task accuracy trade-off:** The MLP fits individual tasks significantly tighter (`~0.001–0.002` MAE) than `STO_tree` (`~0.02–0.05` MAE). `STO_tree`'s advantage is specifically in sequential retention, not raw single-task precision.
4. **Shunting relies on relative channel contrast:** Max-relative shunting separates tasks whose active channels differ in relative strength. It will **not** separate tasks that have identical channel ratios at different uniform scales (e.g., `[0.14, 0.14]` vs. `[0.48, 0.48]`).
5. **Early bias/polarity lock:** Locking `b` and `s` after the first task prevents baseline drift on 2-task benchmarks, but may restrict capacity when scaling to many diverse tasks.

---

## Roadmap

* [ ] Verify negative/flipped-sign dense layouts under matched conditions(current test is inaccurate)

## License

[![License: Hippocratic 3.0](https://img.shields.io/badge/License-Hippocratic_3.0-lightgrey.svg)](https://firstdonoharm.dev)