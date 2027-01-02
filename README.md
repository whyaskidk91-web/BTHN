# BTHN — Synthetic Organoids for Replay-Free Continual Learning

A pure-NumPy, clock-free, strictly local learning architecture (`STO_tree` + `STO_organoid`) designed for **continual nonlinear regression and binary classification** without backpropagation, replay buffers, global step clocks, Adam, or task-boundary labels. Developed on mobile Python (iPhone Juno) and Colab with zero PyTorch/CUDA/`sklearn` dependencies.

> **Scoped claim:** Near-zero drift is conditional on separable regimes or task context; under identical overlapping inputs with conflicting targets and no task indicator, no model beats the conflict floor and BTHN is recency-dominated.

- **Headline synthetic baseline:** `BTHN101` (`BTHN101_benchmarked.ipynb`, `BTHN101_xavier.ipynb`, `BTHN101_xavier_tail.ipynb`)
- **Functional 3D organoid (2-seed control executed):** `BTHN_proto_1.2` (`BTHN_proto_1.2.ipynb`)
- **Unified real continual streams (executed):** `BTHN_real_cl_suite.ipynb` (runs `BTHN_real_v3`, `BTHN_proto_2.0`, `uni_slow`, `DumbCos-Tonic`, `Xavier-MLP`, `Online-EWC-MLP`, `SI-MLP` with per-seed raw rows)
- **Completed Colab final sweep:** `BTHN_final_bench.ipynb` (from `BTHN_colab_final_sweep.ipynb`)
- **Bio-inspired synthetic ablation (3-seed executed):** `BTHN104` (`BTHN104_bio_proto.ipynb`, `M3 + Signed-E`)
- **Audit #4 closure suite (executed):** `BTHN_audit4_closure.ipynb` (`L2-anchor`, overlapping-input conflict test, MLP `lr` sweep, `EWC`/`SI` per-seed rows)
- **Repository:** [whyaskidk91-web/BTHN](https://github.com/whyaskidk91-web/BTHN)
- **License:** Hippocratic License v3.0 (`mil-sv` module)

## Overview & Design Philosophy

- **Pure NumPy:** runs on Colab and mobile Python (iPhone Juno) with no GPU, autograd, `sklearn`, or PyTorch (`matplotlib` only for optional 3D visualization cells).
- **Quick start:** `pip install numpy` (only external dependency), then run `BTHN_real_cl_suite.ipynb` for the real-stream reproduction.
- **Strictly local learning:** weight updates depend only on presynaptic activity, postsynaptic state, local error signals, and per-branch/per-soma stiffness.
- **Zero backpropagation, replay buffers, global step clocks, or Adam:** consolidation, plasticity gating, and neurogenesis are driven by decaying local EMAs (`calm_ema`, `shortage_ema`, `mismatch_ema`, `err_ema`, `neuro_refractory`).
- **Honest baselines:** evaluated against `DumbCos-Tonic`, replay-free `Xavier-MLP`, and *task-boundary-aware* **same-architecture `Online-EWC-MLP` / `SI-MLP`** (`H=160` on synthetic tasks, `H=200/220/256` on real streams, fan-in init `sqrt(1/n_in)`, `lr=0.01`, `±0.5` gradient clip; explicit `end_task` boundary calls).

## 1. Core Model — `BTHN101` (Headline Synthetic Baseline)

`BTHN101` pairs `STO_tree` (Cell 2) and `STO_organoid` (Cell 3):

1. **Dendritic tree unit (`STO_tree`):** hierarchical branch-and-leaf tree with per-branch stiffness (`stiff`) and work accumulation (`work`); learning rates are damped locally by `1.0 / (1.0 + k * stiff)` and `1.0 / (1.0 + k * soma_stiff)`.
2. **Organoid pool (`STO_organoid`):**
   - **Fix 1 — Tonic intensity encoding:** encodes `x` into `2 * n_inputs` ON/OFF rectified channels (`max(0, x)`, `max(0, -x)`) plus **2 appended tonic channels** `[g * s, g * (1 - s)]`, where `s = r / (r + tonic_r0)` and `g = tonic_gain * r` (`r = ||x||`, `tonic_gain = 0.8`, `tonic_r0 = 1.0`); only those 2 appended features carry the tonic radial encoding.
   - **Top-$k$ cosine routing & maturity sharpening:** `p = 1.0 + sharp_max * maturity` (`sharp_max = 16.0`, `rf_min = 0.22`).
   - **Signed-error mismatch neurogenesis:** shortage (`active_count < k_active`, `shortage_ema > 0.35`, `err_ema > 0.15`) or mismatch (`mismatch_ema > 0.45`, `err_ema > 0.22`, gated by `|signed_err_local| > 0.10` so zero-mean noise cancels).
   - **Role-Matched PNN (`RolePNN`):** clock-free homeostatic consolidation with **`soma_max = 2000.0`** (readout) and **`soma_max = 50.0`** (hidden).
   - **Early-LTP eligibility gate:** prevents stiffened immature neurons from being stolen across task orders (`(self.maturity[j] < 0.5 and not any(br["stiff"] > 0 for br in self.hidden[j].branches.values())) or scores[j] >= self.rf_min`).
   - **Explicit RNG isolation:** `rng=np.random.default_rng(sd)` passed into every model instantiation.

### Verified 9-Task 5-Seed Core Suite (`BTHN101_benchmarked.ipynb` Cell 7, `BTHN101_xavier.ipynb` Cell 9, `BTHN101_xavier_tail.ipynb`)

`Skill = 1 - MAE / MAE_mean_baseline`. Total `BTHN101` sweep runtime: `2746.9s`. All 9/9 `Xavier-MLP` rows now have stored outputs (`Test D`, `Stress 1B`, `Stress 2A` verified with per-seed raw rows in `BTHN101_xavier_tail.ipynb`).

| Task | `BTHN101` MAE | `BTHN101` Skill | `BTHN101` Max Drift | Ov | Pool | `DumbCos-Tonic` MAE / Skill / Dr | `Xavier-MLP` (`lr=0.01`) Init → Final MAE / Skill / Dr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T4-fixed** (5 tasks, `ep=30`) | `0.1222±0.0045` | `+0.3274±0.0320` | `0.0000±0.0000` | `0.0` | `22.6` | `0.1546` / `+0.1300` / `0.0000` | `0.1557 → 0.3716±0.0017` / `-1.0848` / `0.5218` |
| **T4-shuffled** (5 tasks, `ep=30`) | `0.1240±0.0045` | `+0.3150±0.0216` | `0.0000±0.0000` | `0.0` | `22.4` | `0.1546` / `+0.1300` / `0.0000` | `0.1556 → 0.4185±0.1055` / `-1.4146` / `0.6176` |
| **FP 45/20** (`ep=30`, `sp=0/5s`) | `0.0900±0.0021` | `+0.3178±0.0143` | `0.0000±0.0000` | `0.0` | `10.0` | `0.1285` / `+0.0299` / `0.0000` | `0.1317 → 0.3821±0.0182` / `-1.8449` / `0.5008` |
| **Test A** (15°, `ep=30`) | `0.1141±0.0189` | `+0.1461±0.1446` | `0.0581±0.0357` | `0.2` | `10.0` | **`0.0853`** / **`+0.3455`** / `0.0000` | `0.1396 → 0.4190±0.0177` / `-2.2493` / `0.5589` |
| **Test B** (10D, `ep=25` / MLP `30`) | `0.1162±0.0068` | `+0.3470±0.0494` | `0.0069±0.0139` | `0.0` | `16.6` | `0.1447` / `+0.1683` / `0.0000` | `0.1449 → 0.6570±0.0015` / `-3.6894` / `1.0717` |
| **Test C** (σ=0.18, `ep=30`, `sp=0/5s`) | `0.0870±0.0078` | `+0.3418±0.0589` | `0.0000±0.0000` | `0.0` | `10.0` | `0.1234` / `+0.0661` / `0.0000` | `0.1274 → 0.3922±0.0043` / `-1.9500` / `0.5296` |
| **Test D** (Q1/Q3, `ep=30`) | `0.1298±0.0042` | `+0.0378±0.0321` | `0.0020±0.0036` | `0.0` | `15.2` | **`0.1068`** / **`+0.2079`** / `0.0000` | `0.1347 → 0.2533±0.0009` / `-0.8948` / `0.2373` |
| **Stress 1B** (radial, `ep=30`) | `0.1018±0.0065` | `+0.1445±0.0520` | `0.0000±0.0001` | `0.0` | `10.0` | `0.1219` / `-0.0189` / `0.0000` | `0.1207 → 0.3279±0.0051` / `-1.6563` / `0.4144` |
| **Stress 2A** (low-ctx, `ep=30`) | `0.2280±0.0745` | `-1.0767±0.6794` | `0.2829±0.1243` | `2.4` | `13.2` | **`0.1091`** / **`+0.0192`** / `0.0000` | `0.1111 → 0.3415±0.0128` / `-2.1140` / `0.4609` |

### Single-Seed Checks, `Test E` & Streaming `T4` (`BTHN101_benchmarked.ipynb`)

- **Cell 4 (`Test 1`, 4-task):** Grow mean `0.0567`, Static `0.0599`, vs `MLP-128` `0.3981`.
- **Cell 5 (`Test 4` saturation & `FP`):** Fixed (`12`) `0.1897`; Neuro (`12→23`) `0.1233`, `total_overlap=0`, `MLP-20` `0.4779`. `FP 45/20`: `0.0878`, `pool=10`, `spawn_log=[]`.
- **Cell 6 (`Test E` — 3-seed neurogenesis, `start=8`, `k=4`):** `sd=0`: `0.1077`, `sd=1`: `0.1022`, `sd=2`: `0.1057` (`Max Drift = +0.0000`, `Overlap = 0` on all 3/3 seeds).
- **ON/OFF channel orthogonality:** positive and negative rectified encoding channels (`max(0, x)`, `max(0, -x)`) are strictly disjoint by construction (`dot = 0.0`). There is no separate stored `Test 3D` notebook cell.
- **Streaming `T4` (`STREAM_SEEDS = [0, 1, 2]`):** `ep=1`: `0.2634±0.0095` (`Sk=-0.5239`, `Dr=0.2485`, `Ov=11.7`); `ep=3`: `0.2382±0.0153` (`Sk=-0.3997`, `Dr=0.2614`, `Ov=11.7`); `ep=10`: `0.1980±0.0063` (`Sk=-0.0286`, `Dr=0.1876`, `Ov=12.0`, `Pool=14.7`); `ep=25`: `0.1244±0.0043` (`Sk=+0.3104`, `Dr=0.0000`, `Ov=0.0`, `Pool=22.3`).

## 2. Functional 3D Organoid — `BTHN_proto_1.2` (Executed Control, `BTHN_proto_1.2.ipynb` Cells 7–8)

Replaces `BTHN101`'s layout-only coordinates (`4.54e-5` off-diagonal coupling) with functional 3D tissue dynamics:
- **3D cortical hemisphere shell (`R = 1.6`):** Fibonacci spiral between equatorial sensory rim (`z = 0`) and apical readout pole (`z = 2.8`), plus clonal budding neurogenesis.
- **Median-distance-scaled Mexican-Hat coupling (`σ_3D`):** `coop_gain = 0.18`, `mh_inh = 0.10`, `diff_lam = 0.12`.
- **PNN-insulated lateral spillover (`v1.1`):** `unwrapped = (stiffs == 0.0).astype(float)` limits diffusive feedback spillover to immature neighbors.
- **Clock-free apoptosis/pruning safeguard (`P`, kept in `v1.2`):** removes dead daughters with verified contiguous readout re-keying (`0..n_roots-1`).
- Stale inherited `BTHN101` outputs in Cells 4–6 have been cleared; Cell 7 (3D visualization PNG) and Cell 8 (`Actual 3D` vs `Permuted 3D`, `seeds=[0, 1]`, per-seed raw rows) are **executed and stored verbatim** (`712.5s`):

| Suite | `Actual-3D` MAE / Sk / Dr / Ov (Pool) | `Perm-3D` MAE / Sk / Dr / Ov (Pool) | Winner |
| :--- | :---: | :---: | :---: |
| **T4-fixed** (`ep=30`) | **`0.1257±0.0014`** / `+0.2993` / `0.0070` / `0.0` (`21.5`) | `0.1281±0.0009` / `+0.2847` / `0.0211` / `0.0` (`21.0`) | Actual 3D |
| **T4-shuffled** (`ep=30`) | **`0.1322±0.0083`** / `+0.2651` / `0.0267` / `0.0` (`24.0`) | `0.1371±0.0067` / `+0.2362` / `0.0187` / `0.0` (`24.0`) | Actual 3D |
| **T4-stream10** (`ep=10`) | **`0.1883±0.0009`** / `+0.0185` / `0.1842` / **`6.5`** (`16.0`) | `0.1905±0.0020` / `+0.0019` / `0.1818` / `8.0` (`14.0`) | Actual 3D |
| **FP 45/20** (`ep=30`) | `0.0905±0.0019` / `+0.3136` / `0.0000` / `0.0` (`10.0`) | `0.0905±0.0016` / `+0.3134` / `0.0000` / `0.0` (`10.0`) | Tie |
| **Test C** (`ep=30`) | **`0.0831±0.0038`** / `+0.3702` / `0.0013` / `0.0` (`10.0`) | `0.0845±0.0084` / `+0.3599` / `0.0000` / `0.0` (`10.0`) | Actual 3D |
| **Test D** (`ep=30`) | **`0.1250±0.0066`** / `+0.0739` / **`0.0000`** / `0.0` (`18.5`) | `0.1430±0.0080` / `-0.0612` / `0.0129` / `0.0` (`14.5`) | Actual 3D |
| **Stress 1B** (`ep=30`) | **`0.1212±0.0073`** / `+0.1994` / `0.0385` / **`0.0`** (`10.0`) | `0.1318±0.0246` / `+0.1503` / `0.0617` / `0.5` (`11.5`) | Actual 3D |
| **Stress 2A** (`ep=30`) | **`0.1340±0.0399`** / `+0.1170` / `0.1005` / **`0.5`** (`14.0`) | `0.1763±0.0121` / `-0.1546` / `0.1968` / `1.5` (`13.5`) | Actual 3D |

*2-seed result: **7/8 wins + 1 tie (`FP 45/20`)** for `Actual-3D`. However, on the larger **5-seed** `BTHN_proto_2.0` sweep below (§3), `Actual 3D` and `Permuted 3D` are at **parity** — so 3D geometry is causal in the routing mechanism but not yet load-bearing at 5 seeds.* Dropped in `v1.2`: `B` (boundary-insulated routing) and `L` (two-layer cortical timescales).

## 3. Colab Final Sweep — `BTHN_proto_2.0` vs Same-Architecture `Online-EWC-MLP` / `SI-MLP` (`BTHN_final_bench.ipynb`)

Executed on Google Colab (execution counts `1–6, 8`, zero errors, zero truncation, `seeds = [0, 1, 2, 3, 4]`, explicit `rng`).

> **Important methodological notes:**
> 1. **Scale note:** `BTHN_final_bench.ipynb` uses a self-contained `build_synthetic_suite()` generator whose target amplitudes differ from `BTHN101_benchmarked.ipynb` Cell 7 (e.g., `T4-fixed` mean-baseline MAE is `~0.088` vs `~0.182` in `BTHN101`). Compare across sections using `Skill`, `Dr`, `Ov`, and rankings rather than raw `MAE`.
> 2. **Model-only seed variance:** `build_synthetic_suite` fixes task data generation to `np.random.default_rng(7)`; the per-seed argument varies model initialization and `T4-shuffled` task order only.
> 3. **Probe-only `Ov`:** `_pair_overlap` measures disjointness on canonical probe vectors rather than real task inputs.
> 4. **Same-architecture EWC/SI (not exact FLOPs-matched):** `Online-EWC-MLP` and `SI-MLP` use fixed `H=160` (`H=256` on `Split-MNIST`), fan-in init `sqrt(1/n_in)`, `lr=0.01`, and `±0.5` gradient clipping; no analytical FLOPs match is computed in `final_bench`.
> 5. **Micro-difference vs `BTHN101`:** `BTHN_proto_2.0` uses `err_local > 0.15` for local mismatch fraction (vs `> 0.22` in `BTHN101`).
> 6. **Exec-count gap:** Cell execution counts run `1–6, 8` (one intermediate run/cell not visible in saved file).

### 9-Task 5-Seed Synthetic Suite (`BTHN_final_bench.ipynb` Cells 5–6)

| Task | `p2.0` **Actual 3D** MAE / Sk / Dr (Pool, sp) | `p2.0` **Permuted 3D** MAE / Sk / Dr (Pool, sp) | `EWC-MLP` (`λ=100`, task-bnd) | `EWC-MLP` (`λ=1000`, task-bnd) | `SI-MLP` (`c=1.0`, task-bnd) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **T4-fixed** (`ep=30`) | **`0.0647±0.0012`** / `+0.2675` / `0.0014` (`20.0`, `2.0`) | `0.0653±0.0030` / `+0.2614` / `0.0077` (`21.2`, `2.4`) | `0.3591±0.0136` / `-3.0473` / `0.6232` | `0.1843±0.0033` / `-1.1057` / `0.2508` | `0.1562±0.0010` / `-0.7954` / `0.1824` |
| **T4-shuffled** (`ep=30`) | `0.0671±0.0055` / `+0.2414` / `0.0141` (`20.0`, `2.0`) | **`0.0659±0.0028`** / `+0.2540` / `0.0099` (`22.0`, `2.6`) | `0.3816±0.0245` / `-3.3120` / `0.5845` | `0.2110±0.0275` / `-1.4138` / `0.4068` | `0.1821±0.0226` / `-1.0865` / `0.3033` |
| **FP 45/20** (`ep=30`) | `0.1378±0.0143` / `-0.5139` / `0.0764` (`13.2`, `0.8`) | **`0.1254±0.0067`** / `-0.3787` / `0.0508` (`13.2`, `0.8`) | `0.5874±0.0102` / `-5.4249` / `0.9979` | `0.5394±0.0114` / `-4.9005` / `0.8953` | `0.5359±0.0133` / `-4.8626` / `0.8875` |
| **Test A** (`ep=30`) | `0.1583±0.0156` / `-0.7472` / `0.1177` (`10.0`, `0.0`) | **`0.1530±0.0150`** / `-0.6926` / `0.1073` (`10.0`, `0.0`) | `0.5891±0.0018` / `-5.1092` / `1.0084` | `0.5515±0.0114` / `-4.7280` / `0.9308` | `0.5516±0.0126` / `-4.7298` / `0.9310` |
| **Test B** (`ep=25`) | `0.1304±0.0036` / `-0.0422` / `0.0270` (`20.0`, `2.0`) | **`0.1264±0.0025`** / `-0.0109` / `0.0143` (`20.0`, `2.0`) | `0.3934±0.0113` / `-2.0633` / `0.5555` | `0.1983±0.0096` / `-0.5675` / `0.1782` | `0.1989±0.0083` / `-0.5721` / `0.1816` |
| **Test C** (`ep=30`) | **`0.0813±0.0005`** / `+0.0927` / **`0.0000`** (`10.0`, `0.0`) | `0.0815±0.0005` / `+0.0906` / `0.0000` (`10.0`, `0.0`) | `0.1143±0.0085` / `-0.2600` / `0.0020` | `0.1363±0.0035` / `-0.4971` / `0.0101` | `0.1327±0.0032` / `-0.4577` / `0.0063` |
| **Test D** (`ep=30`) | `0.2131±0.0088` / `+0.2316` / **`0.0182`** (`15.8`, `1.0`) | `0.2089±0.0086` / `+0.2452` / `0.0084` (`15.4`, `1.0`) | **`0.1195±0.0094`** / **`+0.5711`** / `0.0626` | `0.2001±0.0333` / `+0.2872` / `0.2044` | `0.1544±0.0335` / `+0.4469` / `0.1136` |
| **Stress 1B** (`ep=30`) | **`0.1392±0.0017`** / `+0.1190` / **`0.0004`** (`14.0`, `1.0`) | **`0.1392±0.0014`** / `+0.1191` / `0.0012` (`14.0`, `1.0`) | `0.4047±0.0098` / `-1.2609` / `0.6193` | `0.4917±0.0093` / `-1.6831` / `0.7977` | `0.5603±0.0063` / `-2.0241` / `0.9333` |
| **Stress 2A** (`ep=30`) | **`0.1185±0.0036`** / `+0.2097` / **`0.0000`** (`11.6`, `0.4`) | `0.1188±0.0017` / `+0.2073` / `0.0000` (`11.6`, `0.4`) | `0.3041±0.0380` / `-0.9903` / `0.4655` | `0.3119±0.0421` / `-1.0519` / `0.4264` | `0.3344±0.0391` / `-1.2056` / `0.4306` |

*All `BTHN_proto_2.0` 9-task runs achieved **`Ov = 0.0`**. Total runtime: `p2.0 Actual 3D` `887.3s`, `p2.0 Permuted 3D` `873.2s`, `EWC-100` `105.3s`, `EWC-1000` `107.7s`, `SI-1.0` `103.4s`. Task-boundary-free `BTHN_proto_2.0` beats task-boundary-aware `EWC-MLP` and `SI-MLP` on **8/9 tasks** (losing only `Test D` MAE/Skill, while still keeping **`~11×` lower drift vs `EWC-1000` and `~6×` lower drift vs `SI-1.0`**: `0.0182` vs `0.2044` / `0.1136`).*

### `BTHN_proto_2.0` Streaming `T4` Sweep (`seeds = [0..4]`)

| Epochs | `p2.0` **Actual 3D** MAE / Sk / Dr / Ov / Pool / sp | `p2.0` **Permuted 3D** MAE / Sk / Dr / Ov / Pool / sp |
| :---: | :---: | :---: |
| **`ep = 1`** | `0.3256±0.0217` / `-2.7515` / `0.6252` / `11.6` / `12.0` / `0.0` | `0.3331±0.0355` / `-2.8380` / `0.6330` / `11.2` / `12.0` / `0.0` |
| **`ep = 3`** | **`0.0643±0.0006`** / **`+0.2719`** / `0.0016` / **`0.0`** / `20.0` / `2.0` | **`0.0638±0.0006`** / **`+0.2773`** / `0.0007` / **`0.0`** / `20.0` / `2.0` |
| **`ep = 10`** | `0.0659±0.0020` / `+0.2553` / `0.0030` / **`0.0`** / `20.0` / `2.0` | `0.0653±0.0024` / `+0.2615` / `0.0084` / **`0.0`** / `21.2` / `2.4` |
| **`ep = 25`** | `0.0649±0.0012` / `+0.2661` / `0.0012` / **`0.0`** / `20.0` / `2.0` | `0.0654±0.0030` / `+0.2607` / `0.0074` / **`0.0`** / `21.2` / `2.4` |

`BTHN_proto_2.0` fails at `ep=1` (0 spawns), then **converges completely by `ep=3`** (`Ov=0.0`, `Sk=+0.2719`, `Dr=0.0016`) on this suite (note: different generator amplitudes and seed count than `BTHN101`'s `ep=25` sweep).

**Per-seed reconciliation (`BTHN_audit4_benchmarked.ipynb` `# CELL 6`, `RUN_HEAVY_PER_SEED = True`, plus `BTHN_appendix_dumps.ipynb` Part A `exec=4` / Part B `# CELL 3`, `exec=9`):** All **18/18** `BTHN_proto_2.0` (`Actual 3D` & `Permuted 3D`) 9-task synthetic rows above are verified verbatim to **4 decimal places** with per-seed raw rows (`1391.4s`, zero errors, zero truncation); `BTHN_appendix_dumps.ipynb` archives Part A's heavy 9-task re-run alongside Part B's `T4` streaming (`ep=1,3,10,25`) per-seed rows.

### Apples-to-Apples `BTHN101` vs `BTHN_proto_2.0` on the `final_bench` Generator (`BTHN_audit4_benchmarked.ipynb` Cell 6)

> **Generator note:** This table runs `STO_organoid_101` on `build_synthetic_suite()` (`max_hidden=48`, `seeds=[0..4]`, `3136.4s`), **NOT** §1's original `BTHN101_benchmarked.ipynb` Cell 7 generator (`max_hidden=24/28`). It therefore provides a direct apples-to-apples comparison against `BTHN_proto_2.0` on identical data, not a per-seed dump of §1.

| Task | `BTHN101` (`final_bench` gen) MAE / Sk / Dr (Ov, Pool, sp) | `p2.0 Actual 3D` MAE / Sk / Dr (Ov, Pool, sp) |
| :--- | :---: | :---: |
| **T4-fixed** (`ep=30`) | **`0.0636±0.0036`** / `+0.2763` / **`0.0000`** (`0.0`, `22.0`, `14/5s`) | `0.0647±0.0012` / `+0.2675` / `0.0014` (`0.0`, `20.0`, `10/5s`) |
| **T4-shuffled** (`ep=30`) | **`0.0632±0.0019`** / `+0.2823` / **`0.0002`** (`0.0`, `22.2`, `14/5s`) | `0.0671±0.0055` / `+0.2414` / `0.0141` (`0.0`, `20.0`, `10/5s`) |
| **FP 45/20** (`ep=30`) | `0.3816±0.1427` / `-3.1756` / `0.5944` (`0.6`, `12.4`, `3/5s`) | **`0.1378±0.0143`** / `-0.5139` / **`0.0764`** (`0.0`, `13.2`, `4/5s`) |
| **Test A** (`ep=30`) | `0.5308±0.0640` / `-4.5075` / `0.9029` (`2.8`, `12.4`, `3/5s`) | **`0.1583±0.0156`** / `-0.7472` / **`0.1177`** (`0.0`, `10.0`, `0/5s`) |
| **Test B** (`ep=25`) | `0.1651±0.0691` / `-0.3119` / `0.0967` (`0.0`, `16.0`, `5/5s`) | **`0.1304±0.0036`** / `-0.0422` / **`0.0270`** (`0.0`, `20.0`, `10/5s`) |
| **Test C** (`ep=30`) | **`0.0799±0.0034`** / `+0.1054` / **`0.0000`** (`0.0`, `10.0`, `0/5s`) | `0.0813±0.0005` / `+0.0927` / **`0.0000`** (`0.0`, `10.0`, `0/5s`) |
| **Test D** (`ep=30`) | **`0.2027±0.0449`** / `+0.2678` / `0.0395` (`0.0`, `16.0`, `5/5s`) | `0.2131±0.0088` / `+0.2316` / **`0.0182`** (`0.0`, `15.8`, `5/5s`) |
| **Stress 1B** (`ep=30`) | `0.1576±0.0357` / `+0.0280` / `0.1219` (`0.0`, `12.4`, `3/5s`) | **`0.1392±0.0017`** / `+0.1190` / **`0.0004`** (`0.0`, `14.0`, `5/5s`) |
| **Stress 2A** (`ep=30`) | `0.2017±0.0309` / `-0.3209` / `0.2439` (`2.4`, `14.0`, `5/5s`) | **`0.1185±0.0036`** / `+0.2097` / **`0.0000`** (`0.0`, `11.6`, `2/5s`) |

**`BTHN101` `T4` streaming on `final_bench` generator (`seeds=[0,1,2]`, `max_hidden=48`):** `ep=1`: `0.2835±0.0039` (`Sk=-2.2687`, `Dr=0.5825`, `Ov=0.0`, `Pool=12.0`); `ep=3`: `0.0635±0.0028` (`Sk=+0.2803`, `Dr=0.0005`, `Ov=0.0`, `Pool=20.0`); `ep=10`: `0.0548±0.0031` (`Sk=+0.3785`, `Dr=0.0004`, `Ov=0.0`, `Pool=21.3`); `ep=25`: `0.0599±0.0004` (`Sk=+0.3192`, `Dr=0.0000`, `Ov=0.0`, `Pool=21.3`).

## 4. Real Continual Streams (`BTHN_real_cl_suite.ipynb` Executed + `Split-MNIST`)

All Concrete, Diabetes, and Split-Digits numbers below come **verbatim from stored outputs in `BTHN_real_cl_suite.ipynb`** (runtime `227.4s`, **per-seed raw rows printed** alongside `mean±std`). The `BTHN_real_v3` and `uni_slow` rows were subsequently re-run at the full **5 seeds (`0–4`)** in **`BTHN_seed_closure.ipynb`** (executed, per-seed raw rows printed); the overlapping seeds (`0–2`, resp. `0–1` for `uni_slow`) reproduce the `BTHN_real_cl_suite.ipynb` stored outputs **to the digit**, and the tables below report the 5-seed aggregates for those rows.

> **Real-stream disclosures:**
> - **Full-dataset min-max scaling:** `load_concrete()` and `load_diabetes()` compute min-max bounds over the full dataset (including test rows) prior to the per-task 80/20 split (`rng=42`). Affects all models identically.
> - **`DumbCos-Tonic` `cos_thresh`:** hand-set per dataset (`0.90` Concrete, `0.90` Diabetes, `0.88` Split-Digits).
> - **`Split-MNIST` subsetting:** deterministic first-400-train / first-100-test samples per digit pair (no shuffle).
> - **Kept biological upgrades:** `R` (basal/apical compartmentalization; [Magee \& Grienberger 2020](https://www.google.com/search?q=https%3A%2F%2Fpubmed.ncbi.nlm.nih.gov%2F32075520%2F), `fan_scale = 1 / sqrt(max(1, n_enc / 12))`), `T` (`max_hidden = 48` / `64`), `A` (astrocytic convergence-gated consolidation; Perea et al. 2009; Adamsky et al. 2018; Smirnova et al. 2023), and `uni_slow` (`STO_tree` readout `soma_max=2000.0` + `R` + `stiff += 0.0005`, fully defined in `BTHN_real_cl_suite.ipynb` Cell 3).

### UCI Concrete (`1,030×8`, 3 curing-age tasks, `ep=20`)

| Model | Boundary-Free? | Seeds | Final MAE | Skill | Max Drift | Pool | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BTHN_real_v3` `p1.2-bio(R+T)_act`** | Yes | 5 | **`0.2343±0.0070`** | **`-0.0904±0.0358`** | **`0.1623`** | 41.6 | 7.8s |
| `Online-EWC-MLP` (`lam=1000`) | **No** | 5 | `0.2379±0.0066` | `-0.1260±0.0318` | `0.2795` | `H=200` | 0.5s |
| `BTHN_real_v3` `101-bio(R+T)` | Yes | 5 | `0.2393±0.0085` | `-0.1145±0.0374` | `0.1702` | 43.8 | 9.3s |
| `BTHN_proto_2.0` `p1.2+A_act` | Yes | 5 | `0.2415±0.0043` | `-0.1278±0.0180` | `0.1955` | 36.0 | 3.2s |
| `SI-MLP` (`c=1.0`) | **No** | 5 | `0.2420±0.0064` | `-0.1452±0.0308` | `0.2902` | `H=200` | 0.5s |
| `BTHN_real_v3` `p1.2-bio(R+T)_prm` | Yes | 5 | `0.2435±0.0042` | `-0.1347±0.0173` | `0.1761` | 42.0 | 8.0s |
| `uni_slow` (`STO_tree` + `R` + `slow`) | Yes | 5 | `0.2516±0.0057` | `-0.1795±0.0251` | `0.2267` | 48.0 | 17.3s |
| `Online-EWC-MLP` (`lam=100`) | **No** | 5 | `0.2640±0.0049` | `-0.2461±0.0230` | `0.3372` | `H=200` | 0.5s |
| `DumbCos-Tonic` (`ct=0.90`) | Yes | 5 | `0.2701±0.0000` | `-0.2786±0.0000` | `0.3657` | 16.0 | 0.3s |
| `Xavier-MLP` (no CL) | Yes | 5 | `0.2841±0.0066` | `-0.3354±0.0309` | `0.3734` | `H=200` | 0.2s |

### Real Diabetes (`442×10`, 3 BMI tertiles, `ep=25`)

| Model | Boundary-Free? | Seeds | Final MAE | Skill | Max Drift | Pool | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Online-EWC-MLP` (`lam=100`)** | **No** | 5 | **`0.2477±0.0019`** | **`+0.1925±0.0059`** | **`0.0000`** | `H=220` | 0.3s |
| `Xavier-MLP` (no CL) | Yes | 5 | `0.2498±0.0009` | `+0.1842±0.0031` | `0.0000` | `H=220` | 0.1s |
| `SI-MLP` (`c=1.0`) | **No** | 5 | `0.2527±0.0015` | `+0.1768±0.0049` | `0.0000` | `H=220` | 0.3s |
| `Online-EWC-MLP` (`lam=1000`) | **No** | 5 | `0.2717±0.0041` | `+0.1190±0.0131` | `0.0000` | `H=220` | 0.3s |
| `DumbCos-Tonic` (`ct=0.90`) | Yes | 5 | `0.2764±0.0000` | `+0.0745±0.0000` | `0.0368` | 10.0 | 0.1s |
| `BTHN_real_v3` `p1.2-bio(R+T)_act` | Yes | 5 | `0.2857±0.0114` | `+0.0519±0.0402` | `0.0145` | 22.4 | 3.8s |
| `BTHN_proto_2.0` `p1.2+A_act` | Yes | 5 | `0.2883±0.0054` | `+0.0467±0.0186` | `0.0401` | 16.8 | 1.7s |
| `BTHN_real_v3` `p1.2-bio(R+T)_prm` | Yes | 5 | `0.2909±0.0101` | `+0.0351±0.0335` | `0.0206` | 20.8 | 3.7s |
| `BTHN_real_v3` `101-bio(R+T)` | Yes | 5 | `0.2924±0.0096` | `+0.0322±0.0336` | `0.0251` | 21.6 | 3.7s |
| `uni_slow` (`STO_tree` + `R` + `slow`) | Yes | 5 | `0.2939±0.0085` | `+0.0303±0.0327` | `0.0588` | 48.0 | 10.0s |

### Split-Digits (`1,797×64`, 5 tasks `0v1..8v9`, `ep=10`)

| Model | Boundary-Free? | Seeds | Final MAE | Skill | Max Drift | T0 Acc | Avg Acc | Pool | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BTHN_proto_2.0` `p1.2+A_act`** | Yes | 5 | **`0.3657±0.0154`** | **`+0.4782±0.0221`** | `0.3480` | `75.3%` | `85.4%` | 44.6 | 6.2s |
| `BTHN_real_v3` `p1.2-bio(R+T)_prm` | Yes | 5 | `0.3710±0.0175` | `+0.4708±0.0250` | `0.1495` | **`86.7%`** | **`86.1%`** | 64.0 | 17.9s |
| `BTHN_real_v3` `p1.2-bio(R+T)_act` | Yes | 5 | `0.3791±0.0099` | `+0.4593±0.0141` | `0.1769` | `85.0%` | `85.6%` | 64.0 | 18.4s |
| `BTHN_real_v3` `101-bio(R+T)` | Yes | 5 | `0.3896±0.0155` | `+0.4443±0.0221` | **`0.1258`** | `83.9%` | `84.5%` | 64.0 | 17.2s |
| `Online-EWC-MLP` (`lam=1000`) | **No** | 5 | `0.3980±0.0029` | `+0.4321±0.0041` | `0.5851` | `60.0%` | `80.6%` | `H=256` | 1.2s |
| `SI-MLP` (`c=1.0`) | **No** | 5 | `0.4112±0.0012` | `+0.4132±0.0018` | `0.6359` | `59.4%` | `80.7%` | `H=256` | 1.3s |
| `DumbCos-Tonic` (`ct=0.88`) | Yes | 5 | `0.4418±0.0000` | `+0.3698±0.0000` | `0.6187` | `58.3%` | `76.5%` | 2.0 | 0.2s |
| `Online-EWC-MLP` (`lam=100`) | **No** | 5 | `0.4448±0.0048` | `+0.3652±0.0068` | `0.6902` | `55.6%` | `78.0%` | `H=256` | 1.2s |
| `uni_slow` (`STO_tree` + `R` + `slow`) | Yes | 5 | `0.4662±0.1446` | `+0.3349±0.2063` | `0.2657` | `68.6%` | `77.4%` | 59.6 | 37.4s |
| `Xavier-MLP` (no CL) | Yes | 5 | `0.5296±0.0085` | `+0.2441±0.0121` | `0.7592` | `53.1%` | `70.2%` | `H=256` | 0.5s |

### Split-MNIST (`28×28 = 784`, 5 tasks `0v1..8v9`, `ep=5`, `seeds = [0..4]`, `BTHN_final_bench.ipynb` Cell 7)

| Model | Boundary-Free? | Final MAE | Skill | Max Drift | T0 Acc | Avg Acc | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Online-EWC-MLP` (`lam=1000`)** | **No** | **`0.6893±0.0069`** | **`+0.3043`** | `1.0660` | `39.2%` | **`64.9%`** | 20.2s |
| `SI-MLP` (`c=1.0`) | **No** | `0.7291±0.0075` | `+0.2642` | `1.1540` | `35.8%` | `62.3%` | 23.1s |
| `BTHN_proto_2.0` **Actual 3D** | Yes | `0.8148±0.1366` | `+0.1788` | **`0.8004`** | **`51.4%`** | `60.2%` | 105.1s |

At 784D (`n_enc = 1,570`), `BTHN_proto_2.0` still holds the highest Task-0 retention (`51.4%` vs `39.2% / 35.8%`) and lowest drift (`0.8004` vs `1.0660 / 1.1540`), while `EWC-MLP` and `SI-MLP` achieve lower `Final MAE` (`0.6893 / 0.7291` vs `0.8148±0.1366`) and higher `Avg Acc` (`64.9% / 62.3%` vs `60.2%`) with tighter seed variance.

## 5. `BTHN104` Bio-Inspired Synthetic Ablation (`BTHN104_bio_proto.ipynb`, `seeds = [0, 1, 2]`)

On top of `BTHN101` (Cell 3 only): active dendritic subunits (`n_sub = 3`, `sub_g = 0.25`), Triesch (2005) intrinsic plasticity (`mu = 0.35`, `ip_eta = 0.002 * excit[j]`), and signed-error-gated excitability (`exc_alloc = 1 / (1 + 1.5 * mis_trace)`).

> **Intentional eligibility clause difference vs `BTHN101`:** `BTHN104` gates eligibility on unattenuated `sims[j] ** (1.0 + sharp_max * maturity[j]) >= rf_min` (rather than `scores[j] >= rf_min`) so `exc_alloc` modulates winner selection without shrinking the eligibility set. Stale Cells 7–9 harness headers have been relabelled to `BTHN104`.

Stored 3-seed outputs (`BTHN104_bio_proto.ipynb` Cell 7, `523.3s`, per-seed raw rows included):

| Task | `BTHN104` MAE (`n=3`) | Skill | Max Drift | Ov | Pool | sp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **T4-fixed** (`ep=30`) | **`0.1103±0.0024`** | `+0.3837±0.0177` | `0.0008` | `0.0` | `22.7` | `3.0` |
| **T4-shuffled** (`ep=30`) | **`0.1085±0.0042`** | `+0.3967±0.0330` | `0.0004` | `0.0` | `23.7` | `3.0` |
| **FP 45/20** (`ep=30`, `sd=1` outlier `0.2447`) | `0.1618±0.0587` | `-0.2138±0.4337` | `0.0754` | `0.0` | `10.0` | `0.0` |
| **Test A** (`ep=30`) | `0.1292±0.0093` | `+0.0455±0.0692` | `0.0401` | `0.0` | `11.3` | `0.3` |
| **Test B** (`ep=25`) | `0.1202±0.0040` | `+0.3053±0.0239` | `0.0283` | `0.0` | `18.3` | `2.0` |
| **Test C** (`ep=30`) | `0.1202±0.0106` | `+0.0902±0.0810` | `0.0000` | `0.0` | `10.0` | `0.0` |
| **Test D** (`ep=30`) | **`0.1155±0.0009`** | `+0.1429±0.0071` | `0.0000` | `0.0` | `16.0` | `1.0` |
| **Stress 1B** (`ep=30`) | `0.1216±0.0127` | `-0.0135±0.1009` | `0.0356` | `0.0` | `10.0` | `0.0` |
| **Stress 2A** (`ep=30`) | `0.1708±0.0647` | `-0.5540±0.5955` | `0.1705` | `1.3` | `10.0` | `0.0` |

*Streaming `T4` (`seeds=[0, 1, 2]`): `ep=1`: `0.2111±0.0053` (`Ov=12.0`), `ep=3`: `0.2122±0.0082` (`Ov=12.0`), `ep=10`: `0.1658±0.0257` (`Ov=0.0`, `Pool=14.7`, `sp=0.7`), `ep=25`: `0.1186±0.0044` (`Sk=+0.3400`, `Dr=0.0002`, `Ov=0.0`, `Pool=22.7`). Compared against `BTHN101` (`n=5`), `BTHN104` improves `T4-fixed`, `T4-shuffled`, `Test D`, `Stress 2A`, and `T4 ep=10` (cutting overlap to `0.0`), while trailing on `FP 45/20` (driven by `sd=1: 0.2447`), `Test A`, `Test B`, `Test C`, and `Stress 1B`.*

## 6. Audit #4 Closure Experiments (`BTHN_audit4_closure.ipynb`, `seeds = [0..4]`)

Executed in pure NumPy with explicit `rng=np.random.default_rng(sd)` and **per-seed raw rows printed** for every run.

### 6A. `L2-anchor` (`L2-SP`) Baseline (Task-Boundary-Aware, Same Architecture)

Snapshots `theta_prev` at each `end_task()` and adds `-lam * (theta - theta_prev)` (`lr=0.01`, `±0.5` grad clip).

**`BTHN_final_bench` 9-task synthetic suite (`H=160`, `seeds=[0..4]`):**

| Task | `p2.0` Actual 3D (boundary-free) | `L2-0.1` (`lam=0.1`) | `L2-1.0` (`lam=1.0`) | `L2-10.0` (`lam=10.0`) |
| :--- | :---: | :---: | :---: | :---: |
| **T4-fixed** | **`0.0647±0.0012`** (`Dr=0.0014`) | `0.3064±0.0072` (`Dr=0.4401`) | `0.2179±0.0177` (`Dr=0.4305`) | `0.3212±0.0138` (`Dr=0.3164`) |
| **T4-shuffled** | **`0.0671±0.0055`** (`Dr=0.0141`) | `0.3265±0.0204` (`Dr=0.4938`) | `0.1935±0.0095` (`Dr=0.2737`) | `0.2843±0.0333` (`Dr=0.1785`) |
| **FP 45/20** | **`0.1378±0.0143`** (`Dr=0.0764`) | `0.5970±0.0084` (`Dr=1.0187`) | `0.5636±0.0203` (`Dr=0.9485`) | `0.5054±0.0253` (`Dr=0.7302`) |
| **Test A** | **`0.1583±0.0156`** (`Dr=0.1177`) | `0.6054±0.0058` (`Dr=1.0423`) | `0.5861±0.0130` (`Dr=1.0011`) | `0.5562±0.0129` (`Dr=0.7851`) |
| **Test B** | **`0.1304±0.0036`** (`Dr=0.0270`) | `0.3204±0.0251` (`Dr=0.3343`) | `0.1839±0.0103` (`Dr=0.0769`) | `0.2431±0.0110` (`Dr=0.0301`) |
| **Test C** | **`0.0813±0.0005`** (`Dr=0.0000`) | `0.1914±0.0312` (`Dr=0.1252`) | `0.1765±0.0130` (`Dr=0.0811`) | `0.2113±0.0240` (`Dr=0.0442`) |
| **Test D** | **`0.2131±0.0088`** (`Dr=0.0182`) | `0.3499±0.0243` (`Dr=0.5001`) | `0.4103±0.0351` (`Dr=0.5732`) | `0.4746±0.0651` (`Dr=0.5324`) |
| **Stress 1B** | **`0.1392±0.0017`** (`Dr=0.0004`) | `0.5710±0.0069` (`Dr=0.9690`) | `0.6060±0.0092` (`Dr=1.0190`) | `0.7148±0.0223` (`Dr=0.2430`) |
| **Stress 2A** | **`0.1185±0.0036`** (`Dr=0.0000`) | `0.4808±0.0338` (`Dr=0.7268`) | `0.4542±0.0346` (`Dr=0.6294`) | `0.3879±0.0356` (`Dr=0.4386`) |

*`BTHN_proto_2.0` beats all three `L2-anchor` strengths on **9/9 synthetic tasks** (lower MAE and lower drift on every task).*

**Real continual streams (`seeds=[0..4]`):**

| Dataset | `L2-0.1` Fin / Sk / Dr | `L2-1.0` Fin / Sk / Dr | `L2-10.0` Fin / Sk / Dr |
| :--- | :---: | :---: | :---: |
| **Concrete** (`H=200`) | `0.2764±0.0059` / `-0.3011` / `0.3576` | `0.2381±0.0092` / `-0.1249` / `0.2747` | **`0.2014±0.0054`** / **`+0.0544`** / **`0.1485`** |
| **Diabetes** (`H=220`) | `0.2495±0.0013` / `+0.1866` / `0.0000` | `0.2604±0.0022` / `+0.1494` / `0.0000` | `0.2869±0.0016` / `+0.0705` / `0.0000` |
| **Split-Digits** (`H=256`) | `0.4657±0.0078` (`T0=56.9%`, `Avg=76.3%`) | `0.4360±0.0072` (`T0=60.6%`, `Avg=77.9%`) | `0.4826±0.0168` (`T0=82.2%`, `Avg=73.9%`) |

*Honest note: **`L2-10.0` is the best overall model on `UCI Concrete` (`0.2014`, beating `p1.2-bio(R+T)_act` `0.2343`, `EWC-1000` `0.2379`, and `SI-1.0` `0.2420`)**, while all `L2-anchor` arms trail `BTHN_proto_2.0` (`0.3657`), `BTHN_real_v3` (`0.3710`), and `uni_slow` (`0.4662`, `Avg=77.4%`) on `Split-Digits`.*

### 6B. Genuinely Overlapping Inputs with Conflicting Targets (Skeleton §4.4)

Both tasks draw from the **exact same 2D support** `x ~ Uniform([0.3, 1.3]^2)` (`500` samples/task, bounding-box **IoU = `0.9885`**, cross-task vs within-task NN distance ratio = **`0.91×`**), with exact sign-inverted targets (`y1(x) = -y0(x)`, mean `|y0 - y1| = 0.4384`). The **Bayes-impossible floor** for any context-free single-output model is **`0.2192`** mean MAE.

| Model | `T0_init` | `T0_fin` | `T1_fin` | Mean MAE | Drift (`T0`) | Real-Input Jaccard |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BTHN101`** | `0.1312` | `0.4378` | **`0.1171`** | `0.2775±0.0061` | `+0.3066` | `27.1%` |
| **`p2.0 Actual 3D`** | `0.1231` | `0.4118` | `0.1249` | `0.2684±0.0047` | `+0.2887` | `18.1%` |
| `Xavier-MLP` | `0.1048` | `0.3268` | `0.1347` | **`0.2308±0.0011`** | `+0.2221` | — |
| `EWC-100` (task-bnd) | `0.1048` | `0.3073` | `0.1854` | `0.2463±0.0016` | `+0.2025` | — |
| `EWC-1000` (task-bnd) | `0.1048` | `0.3050` | `0.2009` | `0.2529±0.0027` | `+0.2002` | — |
| `SI-1.0` (task-bnd) | `0.1048` | `0.3065` | `0.2002` | `0.2534±0.0027` | `+0.2018` | — |
| `L2-1.0` (task-bnd) | `0.1048` | `0.3054` | `0.2066` | `0.2560±0.0014` | `+0.2006` | — |
| `L2-10.0` (task-bnd) | `0.1048` | **`0.2273`** | `0.2469` | `0.2371±0.0003` | **`+0.1225`** | — |

*As expected for any task-ID-free single-output learner, no model breaks the `0.2192` conflict floor: `BTHN` favors recency (`T1_fin=0.1171–0.1249`) while `L2-10.0` splits the conflict near zero (`0.2273 / 0.2469`). Near-zero drift in BTHN requires separable input regimes or task context.*

### 6C. `H_match` `Xavier-MLP` Learning-Rate Sweep (`seeds=[0..4]`)

| Task (`H_match`) | `lr = 0.005` Fin / Sk / Dr | `lr = 0.010` Fin / Sk / Dr | `lr = 0.020` Fin / Sk / Dr |
| :--- | :---: | :---: | :---: |
| **T4-fixed** (`397`) | `0.4097±0.0040` / `-1.2471` / `0.5758` | `0.3716±0.0017` / `-1.0848` / `0.5218` | `0.3404±0.0030` / `-0.9184` / `0.4402` |
| **Test D** (`312`) | `0.2473±0.0008` / `-0.8492` / `0.2258` | `0.2533±0.0009` / `-0.8948` / `0.2373` | `0.2597±0.0011` / `-0.9425` / `0.2497` |
| **Stress 2A** (`227`) | `0.3372±0.0147` / `-2.0743` / `0.4520` | `0.3415±0.0128` / `-2.1140` / `0.4609` | `0.3466±0.0091` / `-2.1608` / `0.4699` |

*Confirms the `Xavier-MLP` forgetting gap vs `BTHN101` (`0.1222 / 0.1298 / 0.2280`) is not an artifact of choosing `lr=0.01`.*

## Related Work

- **CLP-SNN** ([arXiv:2511.01553v3](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fhtml%2F2511.01553v3), Oct 2026) — Flat prototype spiking *classifier* on pretrained EfficientNet-B0 features; BTHN learns *from scratch* in pure NumPy with dendritic `RolePNN` consolidation and no backbone.
- **NORACL** ([arXiv:2604.27031](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2604.27031), Jul 2026) — Growing continual learning using backprop MLPs and Fisher/EWC consolidation; BTHN uses strictly local updates without backprop or Fisher matrices.
- **Scardecchia & Zecchina** ([arXiv:2612.30184](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fhtml%2F2612.30184), Dec 18, 2026) — *Dendritic gating and persistent activity enable effective local learning in model recurrent networks*; fixed-topology RNNs rather than clock-free growing continual learners.
- **Neuroscience foundations:** [Magee \& Grienberger (2020)](https://www.google.com/search?q=https%3A%2F%2Fpubmed.ncbi.nlm.nih.gov%2F32075520%2F), Perea et al. (2009) / Adamsky et al. (2018) / Smirnova et al. (2023) (astrocytic modulation & organoid learning), [Carandini \& Heeger (2012)](https://www.google.com/search?q=https%3A%2F%2Fpubmed.ncbi.nlm.nih.gov%2F22108672%2F), Yassa & Stark (2011), and [Aimone, Deng \& Gage (2011)](https://www.google.com/search?q=https%3A%2F%2Fpmc.ncbi.nlm.nih.gov%2Farticles%2FPMC3240575%2F).
- **Classical CL & growth:** EWC (Kirkpatrick et al., 2017), Online-EWC (Schwarz et al., 2018), Synaptic Intelligence (Zenke et al., 2017), Triesch (2005), and GWR/ART.

## Repository File Index & Reproducibility

| Notebook | Status | Purpose |
| :--- | :---: | :--- |
| `BTHN101_benchmarked.ipynb` | Executed | Headline synthetic baseline (`5-seed` 9-task suite, `Test E`, streaming `T4`). |
| `BTHN101_xavier.ipynb` | Executed (6/9) | Replay-free `Xavier-MLP` baseline (`Test D`–`Stress 2A` truncated; same-architecture reference, no analytical FLOPs match claimed in the PDF). |
| `BTHN101_xavier_tail.ipynb` | Executed (3/3) | Standalone 5-seed `Xavier-MLP` completion for `Test D`, `Stress 1B`, `Stress 2A` (with per-seed rows). |
| `BTHN_proto_1.2.ipynb` | Executed (Cells 7–8) | Functional 3D cortical organoid (`PNN`-insulated spillover + pruning `P`), 2-seed Actual vs Permuted 3D control (stale Cells 4–6 outputs cleared). |
| `BTHN_real_v3.ipynb` | Source | Compartmentalized real-stream model definition (`R + T`). |
| `BTHN_proto_2.0.ipynb` | Source | Astrocytic consolidation model definition (`R + T + A`). |
| `BTHN_real_cl_suite.ipynb` | Executed | Unified real-stream suite (`v3`, `p2.0`, `uni_slow`, `DumbCos-Tonic`, `Xavier-MLP`, `EWC`, `SI`) across Concrete, Diabetes, Split-Digits with per-seed raw rows. |
| `BTHN104_bio_proto.ipynb` | Executed (`n=3`) | `BTHN104` (`M3 + Signed-E`) synthetic ablation with fixed Cells 7–9 headers and eligibility documentation. |
| `BTHN_colab_final_sweep.ipynb` | Template | Clean unexecuted Colab runner template matching `BTHN_final_bench.ipynb`. |
| `BTHN_final_bench.ipynb` | Executed | Colab 5-seed `p2.0` Actual vs Permuted 3D synthetic suite, same-architecture `EWC`/`SI`, and `Split-MNIST`. |
| `BTHN_audit4_closure.ipynb` | Executed (Cells 1–5) | `L2-anchor` (`lam=0.1/1/10`), overlapping-input conflict test, MLP `lr` sweep, and per-seed raw rows for `final_bench` `EWC`/`SI`; Cell 6 is a Colab-ready dumper (`RUN_HEAVY_PER_SEED=False`) containing only the `p2.0` (`Actual 3D` & `Permuted 3D`) per-seed raw-row branches; the dumper containing both the `BTHN101` (9-task suite + `T4` streaming `ep=1,3,10,25`) and `p2.0` branches is `BTHN_audit4_benchmarked.ipynb` Cell 6. |
| `BTHN_audit4_benchmarked.ipynb` | Executed (Cells 1–2, 6) | Colab run with `RUN_HEAVY_PER_SEED=True`: Cell 6 executed cleanly (`BTHN101` `3136.4s` on `final_bench` gen + `p2.0` `1391.4s`, 18/18 exact match to §3); Cells 3–5 have no stored outputs in this upload — pair alongside `BTHN_audit4_closure.ipynb` for executed Cells 2–5. |
| `BTHN_seed_closure.ipynb` | Executed | 5-seed closure of the real-stream `BTHN_real_v3` / `uni_slow` rows: re-runs `101-bio(R+T)`, `p1.2-bio(R+T)_act`, `p1.2-bio(R+T)_prm`, and `uni_slow` on Concrete, Diabetes, and Split-Digits at `seeds=[0..4]` with per-seed raw rows printed; overlapping seeds match `BTHN_real_cl_suite.ipynb` stored outputs to the digit. |
| `BTHN_appendix_dumps.ipynb` | Executed | Per-seed raw-row dumps, executed by the author on Colab: Part A re-runs the heavy `BTHN_audit4_benchmarked.ipynb` Cell 6 dumper (`BTHN101` 9-task suite + `T4` streaming and `p2.0` Actual/Permuted 3D 9-task on the `final_bench` generator, 147 rows); Part B adds the `p2.0` `T4` streaming (`ep=1,3,10,25`) per-seed rows for Actual and Permuted 3D (40 rows) that the frozen sweep computed but did not print. Audited: every printed aggregate recomputes from the printed per-seed rows and matches §3 (395/395 fields). |
| `BTHN_s1_dumps.ipynb` | Executed | Per-seed raw-row dumps for the **original §1** `BTHN101_benchmarked.ipynb` Cell 7 generator (`max_hidden=24/28`), executed by the author on Colab: the frozen sweep verbatim plus per-seed print lines; 102 rows (9 suites × `ORG`/`COS` at `seeds=[0..4]`, `T4` streaming `ep=1,3,10,25` at `seeds=[0..2]`). Audited: printed aggregates reproduce §1 to the digit (121 fields, 0 mismatches) and recompute from the printed per-seed rows. |

## Honest Limitations & Still-Open Audit Items

- **3D geometry parity at scale:** `BTHN_proto_1.2` wins 7/8 + 1 tie at 2 seeds, but `BTHN_proto_2.0` `Actual 3D` and `Permuted 3D` are at parity across the 5-seed synthetic suite in `BTHN_final_bench.ipynb` (3W / 5L / 1T on MAE; 3-6-0 Skill, 2-5-2 drift).
- **No single unified winner yet:** `BTHN_proto_2.0` beats same-architecture `EWC`/`SI` on 8/9 synthetic tasks + `Split-Digits` MAE, `BTHN_real_v3` leads `Concrete`, `Split-Digits T0Acc` (`86.7%`) and `AvgAcc` (`86.1%`), and `101-bio(R+T)` leads `Split-Digits` drift (`0.1258`).
- **High-D raw pixels (`Split-MNIST`, 784D):** `BTHN_proto_2.0` preserves Task 0 best (`51.4%` vs `39.2% / 35.8%`) with lower drift (`0.8004` vs `1.0660 / 1.1540`), but trails `EWC-MLP` / `SI-MLP` on `Final MAE` and `Avg Acc` with higher seed variance (`±0.1366`).
- **Global linear trends (`Diabetes`):** `Online-EWC-MLP` (`0.2477`), `Xavier-MLP` (`0.2498`), and `SI-MLP` (`0.2527`) remain ahead of all BTHN variants (`0.2857–0.2939`).
- **Open audit items: none.** Every per-seed raw-row dump is now published. **Closed:** per-seed raw-row dumps for the **original §1 `BTHN101_benchmarked.ipynb` Cell 7 generator** (`max_hidden=24/28`) in `BTHN_s1_dumps.ipynb` (**102 rows**; printed aggregates reproduce §1 to the digit, 121 fields, 0 mismatches); `p2.0`'s `T4` streaming (`ep=1,3,10,25`) per-seed raw rows in `BTHN_appendix_dumps.ipynb` Part B (**40 rows**, Actual + Permuted 3D); the heavy `BTHN101` + `p2.0` `final_bench` per-seed dumps reproduced as the author's own executed run in `BTHN_appendix_dumps.ipynb` Part A (**147 rows**; printed aggregates match §3 on **395/395 fields**); `p2.0` 9-task synthetic per-seed raw rows (**18/18 exact 4-decimal match** in `BTHN_audit4_benchmarked.ipynb` Cell 6); `L2-anchor` baseline, overlapping-input conflicting-target test, MLP `lr` sweep (`0.005/0.01/0.02`), and `EWC`/`SI` synthetic per-seed raw rows (`BTHN_audit4_closure.ipynb` Cells 2–5).
