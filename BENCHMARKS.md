# SteadyState benchmark record

> **Research artifact, not a medical device. Retrospective benchmark on public datasets only; not cleared for clinical use.**

Every number quoted in `README.md` and the Show HN write-up traces to a table below. The tables are generated from stored results by `scripts/29_equal_budget_froc.py` and `scripts/29b_build_benchmarks.py` (nothing is re-fitted by the builder); the generating run directories, score files and reports are named in each section. Protocol for every table: strict leave-one-subject-out, forward-in-time `fit / select / certify / test` splits with a 60 s guard, 60 s re-paged alarms, paired subject-level bootstrap 95% intervals (10,000 resamples). `M0` is a **cross-patient population head** (a linear head fitted on the other patients' labelled windows; zero-shot to the new patient, not zero-shot to seizures), `M1` a naive per-patient probe on `M0`, `M1_bal` a class-balanced standalone per-patient probe, `M3` the gate-certified anchored patch (or `M0` when the gate refuses) and `B4` the causal alarm-rate watchdog (`K = 2`, falls back to `M0` at `tau = 0.5` for 60 minutes).

Contents: [1. CHB-MIT per patient](#1-chb-mit-per-patient) · [2. Operating points and equal budget](#2-operating-points-tau--05-and-equal-alarm-budget) · [3. Sleep-EDF](#3-sleep-edf) · [4. Null and negative results](#4-null-and-negative-results) · [5. Limitations and v0.2 roadmap](#5-limitations-and-v02-roadmap)

## 1. CHB-MIT per patient

Cohort: 24 CHB-MIT patients, of which 18 have at least 4 seizure events (events closer than 300 s are merged) and so can be scored by the 4-way protocol (three seizures to calibrate, at least one to test). **Excluded (6 of 24, fewer than 4 events): chb02, chb07, chb11, chb17, chb19, chb22** (3 events each; they are scored in the 2-seizure mode, section 2). `CBraMod` additionally excludes **chb12** (no single bipolar channel pair is present in every one of its recording files), leaving 17 patients. Stored scores: `results/eng/{ub,cb,lb}_scores_s1` (published) and `results/eng/{ub,cb,lb}_bal_scores_s1` (balanced probe; parity with the published scores verified before use).

### Cohort-level, default operating point (`tau = 0.5`), event sensitivity

| encoder | patients | test seizures | `M0` | `M1` | **`M3`** | gate pass | `M1 - M0` (pts, 95% CI) | `M3 - M0` (pts, 95% CI) | `M3 - M1` (pts, 95% CI) | `M1` macro-F1 vs `M0` (pts) |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `universal-brain-base` | 18 | 125 | 59.3% | 36.3% | **81.7%** | 66.7% (12/18) | -23.0 [-46.8, -0.2] | +22.5 [+6.7, +40.8] | +45.5 [+22.1, +69.5] | -9.8 [-17.1, -2.9] |
| `CBraMod` | 17 | 89 | 26.9% | 35.3% | **72.1%** | 76.5% (13/17) | +8.4 [-20.5, +36.6] | +45.2 [+23.5, +66.9] | +36.8 [+3.4, +66.4] | -0.2 [-6.2, +5.8] |
| `LaBraM` | 18 | 125 | 19.3% | 25.6% | **61.1%** | 83.3% (15/18) | +6.3 [-18.8, +31.6] | +41.7 [+24.4, +59.4] | +35.5 [+6.6, +61.9] | +0.2 [-2.4, +2.9] |

Source: `summary.json` of the published run directories (`results/ub_chb_all24_v3`, `results/cb_chb`, `results/labram_chb_all24_v3`). On `universal-brain-base` the `M1 - M0` interval excludes zero; on `CBraMod` and `LaBraM` it spans zero (positive point estimates).

**Where `M1` erased detection on `universal-brain-base`.** `M1` detects 0% of the test seizures in 11 of 18 patients. In 7 of them `M0` detected at least one seizure and `M1` dropped to 0%: chb04 (100% -> 0%), chb09 (100% -> 0%), chb10 (100% -> 0%), chb13 (11% -> 0%), chb15 (59% -> 0%), chb18 (100% -> 0%), chb20 (80% -> 0%). The other 4 (chb06, chb14, chb16, chb21) are patients where `M0` also detected none. (Six of the seven, `chb04, chb09, chb10, chb15, chb18, chb20`, had `M0` sensitivity of 59% or more.)

### Per patient, `universal-brain-base` (event sensitivity / false alarms per hour at `tau = 0.5`, 60 s re-paged)

| patient | test seizures | `M3` gate | `M0` | `M1` | `M1_bal` | **`M3`** | `M3 + B4` |
|---|---:|---:|---|---|---|---|
| chb01 | 4 | 1 | 1.00 / 0.04 | 1.00 / 0.00 | 1.00 / 3.58 | 1.00 / 0.08 | 1.00 / 0.08 |
| chb03 | 4 | 0 | 0.75 / 0.03 | 1.00 / 8.05 | 1.00 / 19.43 | 0.75 / 0.03 | 0.75 / 0.03 |
| chb04 | 1 | 0 | 1.00 / 2.30 | 0.00 / 0.00 | 0.00 / 1.04 | 1.00 / 2.30 | 1.00 / 2.30 |
| chb05 | 2 | 0 | 1.00 / 0.09 | 1.00 / 0.00 | 1.00 / 29.11 | 1.00 / 0.09 | 1.00 / 0.09 |
| chb06 | 7 | 1 | 0.00 / 0.17 | 0.00 / 0.02 | 1.00 / 13.03 | 0.86 / 8.31 | 0.29 / 2.05 |
| chb08 | 2 | 1 | 1.00 / 0.00 | 1.00 / 29.17 | 1.00 / 34.07 | 1.00 / 1.28 | 1.00 / 0.64 |
| chb09 | 1 | 1 | 1.00 / 0.00 | 0.00 / 0.00 | 1.00 / 19.70 | 1.00 / 2.59 | 1.00 / 1.02 |
| chb10 | 4 | 1 | 1.00 / 0.00 | 0.00 / 0.00 | 1.00 / 0.09 | 1.00 / 0.00 | 1.00 / 0.00 |
| chb12 | 36 | 0 | 0.25 / 0.36 | 0.53 / 1.17 | 0.92 / 26.47 | 0.25 / 0.36 | 0.25 / 0.36 |
| chb13 | 9 | 0 | 0.11 / 0.13 | 0.00 / 0.00 | 0.33 / 3.28 | 0.11 / 0.13 | 0.11 / 0.13 |
| chb14 | 5 | 1 | 0.00 / 0.27 | 0.00 / 0.00 | 1.00 / 0.59 | 1.00 / 0.14 | 1.00 / 0.14 |
| chb15 | 17 | 1 | 0.59 / 0.39 | 0.00 / 0.00 | 0.88 / 5.03 | 0.82 / 0.43 | 0.71 / 0.43 |
| chb16 | 7 | 1 | 0.00 / 3.12 | 0.00 / 0.00 | 0.86 / 0.18 | 0.00 / 0.00 | 0.00 / 0.00 |
| chb18 | 3 | 1 | 1.00 / 0.80 | 0.00 / 0.00 | 1.00 / 3.80 | 1.00 / 1.40 | 1.00 / 1.40 |
| chb20 | 5 | 1 | 0.80 / 0.30 | 0.00 / 0.00 | 1.00 / 8.61 | 1.00 / 0.89 | 1.00 / 0.77 |
| chb21 | 1 | 1 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 3.88 | 1.00 / 0.40 | 1.00 / 0.32 |
| chb23 | 4 | 1 | 0.25 / 0.13 | 1.00 / 0.63 | 1.00 / 6.90 | 1.00 / 0.45 | 0.50 / 0.45 |
| chb24 | 13 | 0 | 0.92 / 0.00 | 1.00 / 20.76 | 1.00 / 37.20 | 0.92 / 0.00 | 0.92 / 0.00 |
| **cohort mean** | 125 | 12/18 | 0.593 / 0.45 | 0.363 / 3.32 | 0.888 / 12.00 | 0.817 / 1.05 | 0.751 / 0.57 |

### Per patient, `CBraMod` (event sensitivity / false alarms per hour at `tau = 0.5`, 60 s re-paged)

| patient | test seizures | `M3` gate | `M0` | `M1` | `M1_bal` | **`M3`** | `M3 + B4` |
|---|---:|---:|---|---|---|---|
| chb01 | 4 | 1 | 0.00 / 0.00 | 1.00 / 0.04 | 1.00 / 8.01 | 1.00 / 0.81 | 1.00 / 0.50 |
| chb03 | 4 | 0 | 0.00 / 0.03 | 1.00 / 14.23 | 1.00 / 16.89 | 0.00 / 0.03 | 0.00 / 0.03 |
| chb04 | 1 | 0 | 1.00 / 0.05 | 0.00 / 0.00 | 1.00 / 3.22 | 1.00 / 0.05 | 1.00 / 0.05 |
| chb05 | 2 | 1 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 6.92 | 1.00 / 0.13 | 1.00 / 0.13 |
| chb06 | 7 | 1 | 0.14 / 3.50 | 0.00 / 0.00 | 1.00 / 27.35 | 0.00 / 0.00 | 0.00 / 0.00 |
| chb08 | 2 | 0 | 0.00 / 0.00 | 1.00 / 17.89 | 1.00 / 40.10 | 0.00 / 0.00 | 0.00 / 0.00 |
| chb09 | 1 | 1 | 1.00 / 0.00 | 0.00 / 0.00 | 1.00 / 13.40 | 1.00 / 2.23 | 1.00 / 0.72 |
| chb10 | 4 | 1 | 0.50 / 0.00 | 0.00 / 0.00 | 1.00 / 7.34 | 1.00 / 0.09 | 1.00 / 0.09 |
| chb13 | 9 | 0 | 0.00 / 0.00 | 0.00 / 0.00 | 0.67 / 5.81 | 0.00 / 0.00 | 0.00 / 0.00 |
| chb14 | 5 | 1 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.54 | 0.80 / 1.13 | 0.60 / 0.95 |
| chb15 | 17 | 1 | 0.00 / 0.00 | 0.00 / 0.00 | 0.94 / 5.93 | 0.88 / 1.85 | 0.71 / 0.86 |
| chb16 | 7 | 1 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 9.36 | 0.57 / 1.10 | 0.57 / 0.55 |
| chb18 | 3 | 1 | 0.00 / 0.20 | 0.00 / 0.00 | 1.00 / 3.80 | 1.00 / 1.40 | 1.00 / 1.40 |
| chb20 | 5 | 1 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 9.62 | 1.00 / 4.45 | 0.40 / 1.72 |
| chb21 | 1 | 1 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 13.66 | 1.00 / 0.40 | 1.00 / 0.40 |
| chb23 | 4 | 1 | 0.00 / 0.00 | 1.00 / 3.09 | 1.00 / 8.78 | 1.00 / 1.12 | 0.75 / 0.49 |
| chb24 | 13 | 1 | 0.92 / 0.00 | 1.00 / 5.14 | 1.00 / 36.28 | 1.00 / 19.11 | 1.00 / 2.11 |
| **cohort mean** | 89 | 13/17 | 0.269 / 0.22 | 0.353 / 2.38 | 0.977 / 12.82 | 0.721 / 1.99 | 0.649 / 0.59 |

### Per patient, `LaBraM` (event sensitivity / false alarms per hour at `tau = 0.5`, 60 s re-paged)

| patient | test seizures | `M3` gate | `M0` | `M1` | `M1_bal` | **`M3`** | `M3 + B4` |
|---|---:|---:|---|---|---|---|
| chb01 | 4 | 1 | 0.25 / 0.00 | 0.00 / 0.00 | 1.00 / 5.16 | 1.00 / 1.89 | 0.50 / 0.89 |
| chb03 | 4 | 0 | 0.00 / 0.03 | 1.00 / 9.73 | 1.00 / 22.45 | 0.00 / 0.03 | 0.00 / 0.03 |
| chb04 | 1 | 1 | 1.00 / 0.09 | 0.00 / 0.00 | 1.00 / 2.61 | 1.00 / 0.07 | 1.00 / 0.07 |
| chb05 | 2 | 1 | 0.50 / 0.30 | 0.50 / 0.00 | 1.00 / 32.72 | 1.00 / 1.25 | 1.00 / 0.64 |
| chb06 | 7 | 1 | 0.00 / 0.06 | 0.00 / 0.00 | 0.71 / 16.85 | 0.71 / 12.84 | 0.29 / 2.24 |
| chb08 | 2 | 1 | 0.00 / 0.00 | 1.00 / 32.44 | 1.00 / 36.55 | 1.00 / 7.95 | 1.00 / 1.35 |
| chb09 | 1 | 1 | 1.00 / 0.51 | 0.00 / 0.00 | 1.00 / 14.20 | 1.00 / 1.00 | 1.00 / 0.85 |
| chb10 | 4 | 1 | 0.50 / 2.83 | 0.00 / 0.00 | 1.00 / 0.62 | 1.00 / 0.09 | 1.00 / 0.09 |
| chb12 | 36 | 0 | 0.00 / 0.00 | 0.36 / 1.58 | 0.78 / 9.33 | 0.00 / 0.00 | 0.00 / 0.00 |
| chb13 | 9 | 1 | 0.00 / 0.13 | 0.00 / 0.00 | 0.56 / 3.28 | 0.56 / 1.77 | 0.44 / 1.26 |
| chb14 | 5 | 1 | 0.00 / 0.77 | 0.00 / 0.00 | 1.00 / 1.26 | 0.40 / 0.36 | 0.40 / 0.36 |
| chb15 | 17 | 1 | 0.00 / 0.00 | 0.00 / 0.00 | 0.71 / 5.42 | 0.29 / 0.28 | 0.24 / 0.16 |
| chb16 | 7 | 1 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| chb18 | 3 | 1 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 2.20 | 1.00 / 0.20 | 1.00 / 0.20 |
| chb20 | 5 | 1 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 7.48 | 0.80 / 1.96 | 0.80 / 0.95 |
| chb21 | 1 | 1 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 14.71 | 0.00 / 0.89 | 0.00 / 0.89 |
| chb23 | 4 | 1 | 0.00 / 0.00 | 0.75 / 0.85 | 1.00 / 4.26 | 1.00 / 1.61 | 1.00 / 0.76 |
| chb24 | 13 | 0 | 0.23 / 0.00 | 1.00 / 22.23 | 1.00 / 40.69 | 0.23 / 0.00 | 0.23 / 0.00 |
| **cohort mean** | 125 | 15/18 | 0.193 / 0.26 | 0.256 / 3.71 | 0.875 / 12.21 | 0.611 / 1.79 | 0.550 / 0.60 |

The worst-patient alarm storm after certification is `chb06` on `universal-brain-base` (`M3`: 8.31 FA/h, sensitivity 0.86). `B4` cuts that patient to 2.05 FA/h (4.1x) and its sensitivity to 0.29; the cohort mean goes from 0.817 / 1.05 to 0.751 / 0.57. After `B4` the worst patient is `chb04` at 2.30 FA/h, a patient `B4` does not change (`M0` is also 2.30 there), so the cohort worst-patient figure falls 8.31 -> 2.30 (3.6x) but the per-patient cut on `chb06` is 8.31 -> 2.05 at a sensitivity cost of 86% -> 29%.

### Legacy merged-alarm false alarms per hour (continuity with the earlier result tables)

| encoder | `M0` | `M1` | `M1_bal` | `M3` |
|---|---:|---:|---:|---:|
| `universal-brain-base` | 0.39 | 0.93 | 3.30 | 0.85 |
| `CBraMod` | 0.21 | 1.22 | 6.40 | 1.33 |
| `LaBraM` | 0.24 | 1.15 | 4.73 | 1.52 |

Same scores, alarms merged instead of re-paged every 60 s. The re-paged definition is used everywhere else.

## 2. Operating points: `tau = 0.5` and equal alarm budget

Two operating points are reported side by side because they answer different questions. **`tau = 0.5`** is the default argmax point the library deploys: it shows what the certified patch does to sensitivity *and* to false alarms per hour (re-paged every 60 s), and what `B4` takes back. **Equal alarm budget** is the valid FROC: for each arm, the best mean event sensitivity over the locked threshold grid (89 logit-spaced thresholds, the same grid for every arm) among points with mean false alarms per hour at or below the budget (<= 0.25 or <= 0.50 FA/h) and mean predicted-positive fraction <= 5%. The threshold is an oracle on the test streams for **every** arm (the comparison is like for like, it is not a deployable operating point). `B4` is applied at every threshold of the grid (`K = 2`, fallback `M0` at `tau = 0.5`). Intervals: 10,000-resample paired subject bootstrap, seed 42, every statistic recomputed on each resample. Generated by `scripts/29_equal_budget_froc.py` after a parity check that `M0 / M1 / M3` of the balanced-probe score directory equal the published scores (float32 tolerance); the `tau = 0.5` columns reproduce the published cohort numbers.

### `universal-brain-base` (18 patients)

| arm | `tau = 0.5` sensitivity | mean FA/h | worst patient FA/h | valid FROC <= 0.25 FA/h (95% CI) | valid FROC <= 0.50 FA/h (95% CI) |
|---|---:|---:|---:|---|---|
| `M0` population head | 59.3% | 0.45 | 3.12 (chb16) | 42.5% [25.4, 72.8] | 59.3% [32.1, 84.8] |
| `M1` naive probe | 36.3% | 3.32 | 29.17 (chb08) | 17.2% [5.6, 35.1] | 17.2% [6.9, 37.2] |
| `M1_bal` balanced probe | 88.8% | 12.00 | 37.20 (chb24) | 10.3% [0.9, 67.6] | 10.3% [2.8, 70.6] |
| **`M3` certified patch** | 81.7% | 1.05 | 8.31 (chb06) | 55.7% [28.0, 77.6] | 62.0% [41.2, 89.1] |
| **`M3 + B4`** watchdog | 75.1% | 0.57 | 2.30 (chb04) | 53.9% [34.6, 77.5] | 71.2% [46.3, 88.9] |

| paired difference (pts, 95% CI) | valid FROC <= 0.25 | valid FROC <= 0.50 |
|---|---|---|
| `M3 - M0` | +13.2 [-18.9, +35.9] | +2.7 [-18.8, +36.4] |
| `M3 + B4 - M0` | +11.4 [-13.4, +35.6] | +11.9 [-11.8, +36.7] |
| `M3 + B4 - M3` | -1.8 [-6.7, +15.7] | +9.2 [-6.4, +20.8] |
| `M1 - M0` | -25.3 [-53.2, -2.5] | -42.1 [-64.9, -9.7] |
| `M1_bal - M0` | -32.2 [-63.4, +25.4] | -49.0 [-74.7, +20.3] |
| `M3 - M1` | +38.5 [+5.6, +63.3] | +44.8 [+15.7, +72.6] |

### `CBraMod` (17 patients)

| arm | `tau = 0.5` sensitivity | mean FA/h | worst patient FA/h | valid FROC <= 0.25 FA/h (95% CI) | valid FROC <= 0.50 FA/h (95% CI) |
|---|---:|---:|---:|---|---|
| `M0` population head | 26.9% | 0.22 | 3.50 (chb06) | 26.9% [7.2, 51.5] | 26.9% [9.2, 52.9] |
| `M1` naive probe | 35.3% | 2.38 | 17.89 (chb08) | 5.9% [5.9, 32.4] | 19.1% [7.4, 36.8] |
| `M1_bal` balanced probe | 97.7% | 12.82 | 40.10 (chb08) | 6.4% [4.4, 59.7] | 35.2% [8.8, 66.2] |
| **`M3` certified patch** | 72.1% | 1.99 | 19.11 (chb24) | 39.6% [19.2, 64.7] | 50.6% [32.9, 72.6] |
| **`M3 + B4`** watchdog | 64.9% | 0.59 | 2.11 (chb24) | 51.1% [29.6, 70.6] | 57.3% [41.2, 79.7] |

| paired difference (pts, 95% CI) | valid FROC <= 0.25 | valid FROC <= 0.50 |
|---|---|---|
| `M3 - M0` | +12.7 [-18.0, +39.8] | +23.8 [-6.8, +47.3] |
| `M3 + B4 - M0` | +24.2 [-5.0, +45.0] | +30.4 [+4.7, +52.0] |
| `M3 + B4 - M3` | +11.5 [-1.7, +30.2] | +6.7 [-3.5, +29.4] |
| `M1 - M0` | -21.0 [-41.2, +10.4] | -7.7 [-35.3, +13.9] |
| `M1_bal - M0` | -20.5 [-41.2, +32.7] | +8.4 [-33.4, +37.5] |
| `M3 - M1` | +33.7 [-1.8, +54.4] | +31.5 [+5.9, +57.9] |

### `LaBraM` (18 patients)

| arm | `tau = 0.5` sensitivity | mean FA/h | worst patient FA/h | valid FROC <= 0.25 FA/h (95% CI) | valid FROC <= 0.50 FA/h (95% CI) |
|---|---:|---:|---:|---|---|
| `M0` population head | 19.3% | 0.26 | 2.83 (chb10) | 8.8% [2.8, 30.6] | 19.3% [8.1, 36.0] |
| `M1` naive probe | 25.6% | 3.71 | 32.44 (chb08) | 10.8% [2.6, 23.6] | 12.3% [5.6, 26.8] |
| `M1_bal` balanced probe | 87.5% | 12.21 | 40.69 (chb24) | 10.9% [2.6, 35.2] | 14.7% [3.6, 51.2] |
| **`M3` certified patch** | 61.1% | 1.79 | 12.84 (chb06) | 34.9% [16.7, 52.5] | 41.2% [22.5, 60.3] |
| **`M3 + B4`** watchdog | 55.0% | 0.60 | 2.24 (chb06) | 34.5% [19.3, 55.4] | 42.3% [29.0, 67.5] |

| paired difference (pts, 95% CI) | valid FROC <= 0.25 | valid FROC <= 0.50 |
|---|---|---|
| `M3 - M0` | +26.2 [-4.5, +43.7] | +21.9 [-0.3, +43.3] |
| `M3 + B4 - M0` | +25.7 [-0.8, +46.4] | +23.0 [+6.4, +49.1] |
| `M3 + B4 - M3` | -0.4 [-2.8, +17.6] | +1.1 [-4.2, +25.5] |
| `M1 - M0` | +2.0 [-22.2, +13.7] | -7.0 [-24.9, +11.0] |
| `M1_bal - M0` | +2.1 [-21.2, +25.0] | -4.7 [-23.8, +31.4] |
| `M3 - M1` | +24.2 [+4.5, +41.8] | +28.9 [+6.9, +48.1] |

**Reading the two operating points together.**
- At `tau = 0.5` the certified patch raises sensitivity on all three encoders, and also raises false alarms (mean FA/h `M0 -> M3`: 0.45 -> 1.05, 0.22 -> 1.99, 0.26 -> 1.79). `B4` brings the mean to 0.57-0.60 FA/h at a sensitivity cost of 6-7 points.
- At an equal alarm budget the `M3 - M0` gain is **modest on `universal-brain-base`**, where `M0` is already the strongest head (+2.7 pts at <= 0.50 FA/h and +13.2 pts at <= 0.25; `M3 + B4 - M0` +11.9 / +11.4), and **larger on the weaker cross-patient heads** (`CBraMod` +23.8 / +12.7, with `B4` +30.4 / +24.2; `LaBraM` +21.9 / +26.2, with `B4` +23.0 / +25.7).
- With 17-18 patients these intervals are wide: no `M3 - M0` equal-budget interval excludes zero; the `M3 + B4 - M0` interval at <= 0.50 FA/h excludes zero on `CBraMod` and `LaBraM` only. The equal-budget evidence for a gain on `universal-brain-base` is therefore weak, while the `tau = 0.5` gain (+22.5 pts, interval above zero) comes with more than double the false alarms.
- `M1` and `M1_bal` do not recover at an equal budget: `M1_bal` reaches 87-98% sensitivity at `tau = 0.5` only by raising false alarms to 12.0-12.8 FA/h, and its valid-FROC sensitivity at <= 0.50 FA/h is 10.3% (`universal-brain-base`), 35.2% (`CBraMod`) and 14.7% (`LaBraM`).

### 2-seizure mode (24 / 23 / 24 patients)

The 4-way protocol needs 4 seizure events (three to calibrate, one to test). A 2-seizure mode (`scripts/25a_two_event_scores.py`, `25b_two_event_eval.py`) calibrates on the first two seizures with the solver hyper-parameters frozen (no per-patient selection slice), adding the 6 excluded patients: **24 patients for `universal-brain-base` and `LaBraM`, 23 for `CBraMod`** (chb12 excluded). Part A re-scores the 18 / 17 common patients on the same test windows; Part B scores every eligible patient on its own stream after seizure 2. Source: stored per-run outputs of `scripts/25b_two_event_eval.py`.

| encoder | arm | A: sens, 4-way -> 2-event | A: FA/h, 4-way -> 2-event | B: expanded-cohort sens | B: mean FA/h | B: worst-patient FA/h | B: gate pass |
|---|---|---|---|---:|---:|---:|---:|
| `universal-brain-base` | `M0` | 0.593 -> 0.593 | 0.45 -> 0.45 | 0.715 | 0.53 | 5.32 |  |
| `universal-brain-base` | `M3` | 0.817 -> 0.823 | 1.05 -> 1.76 | 0.866 | 1.53 | 8.07 | 17/24 |
| `universal-brain-base` | `M3 + B4` | 0.751 -> 0.761 | 0.57 -> 0.84 | 0.825 | 0.76 | 2.46 |  |
| `CBraMod` | `M0` | 0.269 -> 0.269 | 0.22 -> 0.22 | 0.289 | 0.18 | 3.54 |  |
| `CBraMod` | `M3` | 0.721 -> 0.696 | 1.99 -> 3.17 | 0.693 | 3.05 | 16.67 | 17/23 |
| `CBraMod` | `M3 + B4` | 0.649 -> 0.492 | 0.59 -> 1.05 | 0.521 | 0.95 | 3.58 |  |
| `LaBraM` | `M0` | 0.193 -> 0.193 | 0.26 -> 0.26 | 0.258 | 0.29 | 5.11 |  |
| `LaBraM` | `M3` | 0.611 -> 0.522 | 1.79 -> 1.80 | 0.632 | 1.57 | 12.33 | 18/24 |
| `LaBraM` | `M3 + B4` | 0.550 -> 0.434 | 0.60 -> 0.62 | 0.509 | 0.70 | 3.77 |  |

**Pre-registered bar: not passed.** The bar was (i) zero leakage, (ii) more patients scorable, (iii) the `M3` sensitivity on the common stream within 3.0 points of the 4-way result, and (iv) the `M3 + B4` false-alarm difference to the 4-way run at most +0.05 FA/h. Criteria (i) and (ii) hold, but no encoder satisfies both (iii) and (iv):

- `universal-brain-base`: (ii) more patients scorable: PASS (+6); (iii) |M3 sensitivity difference| <= 3.0 pts on the common stream: PASS (+0.6); (iv) M3 + B4 FA/h difference <= +0.05: FAIL (+0.27)
- `CBraMod`: (ii) more patients scorable: PASS (+6); (iii) |M3 sensitivity difference| <= 3.0 pts on the common stream: PASS (-2.5); (iv) M3 + B4 FA/h difference <= +0.05: FAIL (+0.46)
- `LaBraM`: (ii) more patients scorable: PASS (+6); (iii) |M3 sensitivity difference| <= 3.0 pts on the common stream: FAIL (-8.9); (iv) M3 + B4 FA/h difference <= +0.05: PASS (+0.02)

The 2-seizure mode is therefore reported as a coverage extension, not as a replacement for the 4-way protocol: it scores more patients, with higher false-alarm rates.

*Support caveat for the 2-seizure numbers.* They were produced before the `require_critical_support` default (section 3). chb16 (2 certify seizure windows) on 3 encoder(s): fewer than 3 certify seizure windows, so the default gate would now refuse that patient's patch (the patient then stays on `M0`). The 2-seizure tables above were not re-run.

### Online conformal control and cohort-warm-started Mondrian (CHB-MIT)

`M4`: online Adaptive Conformal Inference (ACI, `alpha = 0.05`) and per-class Mondrian conformal control; `p0` = stream scored by the global head `M0`, `p3` = by the deployed `M3`. Warm start seeds the seizure-score buffer from strictly out-of-fold reference subjects (`scripts/04_warmstart_mondrian.py`, `alpha_sz = 0.15`). Marginal ACI holds the 5% error over *all* windows, not per class: it leaves most strict seizure windows uncovered.

| encoder | marginal ACI set miscoverage | static miscoverage | strict seizure-window miscoverage, marginal ACI (on `M3`) | cold Mondrian abstention | warm Mondrian abstention `p0` -> `p3` | seizure-event coverage (`p3`) | non-seizure windows flagged / h (`p3`) |
|---|---:|---:|---:|---:|---|---:|---:|
| `universal-brain-base` | 5.0% | 8.4% | 53.3% | 64.6% | 34.9% -> **15.5%** | 99.7% | 69.1 |
| `CBraMod` | 5.0% | 6.8% | 57.1% | 71.8% | 73.0% -> **33.2%** | 96.6% | 148.8 |
| `LaBraM` | 5.0% | 5.6% | 62.4% | 71.2% (cold, per-subject mean) | not stored | not stored | not stored |

Sources: `per_subject.csv` of the published run directories (set miscoverage, strict seizure-window miscoverage, cold Mondrian abstention); `results/ub_chb_probs_oof/warmstart_oof.json` and `results/cb_chb/warmstart.json` (warm start). Seizure windows that the marginal ACI misses *and* that are not even flagged as abstentions ("silent misses"): 18.1% on `universal-brain-base` and 35.6% on `LaBraM` (stored run summary, not checked into this repository); the `CBraMod` figure is not stored as a pooled number. The warm start was not run for `LaBraM`. Warm-start abstention (`alpha_sz = 0.15`) is encoder dependent: the 15.5% headline (about 69 non-seizure windows per hour at 99.7% seizure-event coverage) is the patched `universal-brain-base` stream; the unpatched `universal-brain-base` global head abstains on 34.9%, and `CBraMod` abstains on 33.2% (patched) and 73.0% (unpatched global head).

### CPU fit time (stored per-patient `fit_ms`)

| run | encoder dim | patients / subjects | median fit | range |
|---|---:|---:|---:|---|
| CHB-MIT `CBraMod` | 200 | 17 | 0.33 s | 0.05-1.80 s |
| CHB-MIT `LaBraM` | 200 | 18 | 0.23 s | 0.06-1.36 s |
| CHB-MIT `universal-brain-base` | 768 | 18 | 0.82 s | 0.12-5.32 s |
| Sleep-EDF `CBraMod`, 70% of night 1 | 200 | 75 | 0.25 s | 0.19-0.81 s |
| Sleep-EDF `LaBraM`, 70% of night 1 | 200 | 75 | 0.26 s | 0.20-0.78 s |
| Sleep-EDF `universal-brain-base`, 70% of night 1 | 768 | 75 | 0.76 s | 0.53-2.31 s |

The fit includes the on-`select` hyper-parameter search of the anchored solver. These are the measured per-patient times from the benchmark runs on the benchmark machine's CPU; they are the only timing data stored, so no per-window-count scaling claim is made.

## 3. Sleep-EDF

75 two-night subjects (Sleep-EDF Expanded); fit on Night 1, test on Night 2; critical class `N1`. The calibration budget is the amount of Night 1 used for `fit`: the first 5 minutes, the first 30 minutes, or the first 70% (the last 30% of Night 1 is reserved for `select` and `certify`, so the `certify` slice is identical across budgets).

### Gate and ladder

| encoder | calibration | gate pass | `M3 - M0` macro-F1 (pts, 95% CI) | `M1 - M0` macro-F1 (pts) | `M3 - M0` `N1` recall (pts) |
|---|---|---:|---|---|---|
| `CBraMod` | 5 min | 2.7% | -0.8 [-2.0, +0.0] | -48.4 [-50.8, -45.7] | -0.2 [-0.6, +0.0] |
| `CBraMod` | 30 min | 6.7% | -2.3 [-4.7, -0.5] | -43.7 [-46.4, -41.0] | +2.4 [+0.2, +5.3] |
| `CBraMod` | 70% of Night 1 | 28.0% | +0.9 [-0.0, +1.8] | -1.3 [-3.8, +1.0] | +2.4 [+0.8, +4.1] |
| `LaBraM` | 5 min | 2.7% | -0.9 [-2.3, +0.0] | -48.8 [-51.2, -46.4] | -0.2 [-0.7, +0.0] |
| `LaBraM` | 30 min | 5.3% | -1.9 [-3.9, -0.3] | -45.6 [-48.1, -43.1] | +1.1 [-0.2, +3.0] |
| `LaBraM` | 70% of Night 1 | 24.0% | +0.5 [-0.4, +1.3] | -1.7 [-4.0, +0.6] | +2.8 [+1.1, +4.8] |
| `universal-brain-base` | 5 min | 4.0% | -1.6 [-3.7, +0.0] | -50.9 [-53.3, -48.4] | -0.9 [-2.5, +0.0] |
| `universal-brain-base` | 30 min | 4.0% | -1.8 [-4.0, +0.0] | -44.6 [-47.2, -42.0] | +0.4 [-0.7, +1.9] |
| `universal-brain-base` | 70% of Night 1 | 20.0% | +0.5 [-0.2, +1.3] | -2.0 [-4.3, +0.3] | +2.3 [-0.1, +5.0] |

Sources: `summary.json` of the stored runs. With 5 or 30 minutes of Night 1 the naive probe (`M1`) loses 0.44-0.51 macro-F1 (deep sleep and REM have not occurred yet), the gate refuses 93-97% of those fits so `M3` stays on `M0`, and the few patches that do pass leave a small negative cohort mean: at 30 minutes `LaBraM` -1.9 pts [-3.9, -0.3] and `CBraMod` -2.3 pts [-4.7, -0.5] (`universal-brain-base` -1.8 [-4.0, 0.0]). With 70% of Night 1 the gain is on the hardest stage (`N1` recall) and the macro-F1 interval spans zero for `CBraMod` and `universal-brain-base`.

### Online ACI on Sleep-EDF Night 2 (`alpha = 0.05`, set miscoverage over all windows)

| encoder | calibration | online ACI | static split conformal |
|---|---|---:|---:|
| `CBraMod` | 5 min | 4.8% | 6.4% |
| `CBraMod` | 30 min | 4.8% | 8.9% |
| `CBraMod` | 70% of Night 1 | 4.8% | 6.7% |
| `LaBraM` | 5 min | 4.8% | 6.3% |
| `LaBraM` | 30 min | 4.8% | 8.3% |
| `LaBraM` | 70% of Night 1 | 4.8% | not stored in this run |
| `universal-brain-base` | 5 min | 4.8% | 6.8% |
| `universal-brain-base` | 30 min | 4.7% | 9.1% |
| `universal-brain-base` | 70% of Night 1 | 4.8% | 7.3% |

Assumes an immediate true label after every window (delayed feedback is future work).

### Balanced probe (`M1_bal`) on Sleep-EDF

`M1_bal` is a class-balanced standalone probe (inverse-frequency weights over the classes present in the fit slice, `lambda_l2 = 1e-3`, untuned; a stage with no examples gets weight 0). `scripts/24c_balanced_probe_sleep.py`, parity with the published run verified. Source: stored per-run outputs of `scripts/24c_balanced_probe_sleep.py`.

| encoder | calibration | classes seen in fit slice (median) | `M0` macro-F1 | `M1` vs `M0` (pts) | **`M1_bal` vs `M0` (pts, 95% CI)** | `M3` vs `M0` (pts) |
|---|---|---:|---:|---|---|---|
| `CBraMod` | 5 min | 1 of 5 | 0.576 | -48.39 [-50.85, -45.72] | **-48.39 [-50.85, -45.72]** | -0.77 [-1.96, +0.00] |
| `CBraMod` | 30 min | 2 of 5 | 0.576 | -43.72 [-46.35, -40.98] | **-43.55 [-46.19, -40.80]** | -2.35 [-4.68, -0.48] |
| `CBraMod` | 70% of Night 1 | 5 of 5 | 0.576 | -1.34 [-3.78, +1.03] | **-1.68 [-4.51, +1.04]** | +0.86 [-0.01, +1.84] |
| `LaBraM` | 5 min | 1 of 5 | 0.580 | -48.81 [-51.16, -46.37] | **-48.81 [-51.16, -46.37]** | -0.89 [-2.26, +0.00] |
| `LaBraM` | 30 min | 2 of 5 | 0.580 | -45.61 [-48.06, -43.08] | **-45.79 [-48.28, -43.19]** | -1.89 [-3.93, -0.32] |
| `LaBraM` | 70% of Night 1 | 5 of 5 | 0.580 | -1.65 [-4.00, +0.65] | **-1.50 [-4.01, +0.98]** | +0.47 [-0.40, +1.33] |
| `universal-brain-base` | 5 min | 1 of 5 | 0.601 | -50.92 [-53.32, -48.40] | **-50.92 [-53.32, -48.40]** | -1.62 [-3.71, +0.00] |
| `universal-brain-base` | 30 min | 2 of 5 | 0.601 | -44.62 [-47.19, -42.00] | **-44.96 [-47.54, -42.28]** | -1.75 [-3.98, +0.00] |
| `universal-brain-base` | 70% of Night 1 | 5 of 5 | 0.601 | -1.99 [-4.29, +0.25] | **-3.65 [-6.19, -1.15]** | +0.45 [-0.22, +1.28] |

Balanced weighting cannot create a stage that was never seen: at 5 minutes the fit slice holds one class, so `M1_bal` is identical to `M1` and collapses to macro-F1 0.092. At 70% of Night 1 `M1_bal` is not better than `M0` (all intervals span zero or are negative).

### Strict-support rule (`require_critical_support`, `require_all_class_support`)

From the stored shards: **72 of 75 subjects have fewer than 3 `certify` windows of at least one stage** in the tail-of-night `certify` slice (per stage: Wake 0, N1 8, N2 7, N3 66, REM 36). The critical class `N1` lacks support in 8 subjects.

| encoder | calibration | gate pass (rule as published) | with `require_critical_support` (new default) | with `require_all_class_support=True` |
|---|---|---:|---:|---:|
| `CBraMod` | 5 min | 2/75 = 2.7% | 1/75 = 1.3% | 0/75 = 0.0% |
| `CBraMod` | 30 min | 5/75 = 6.7% | 4/75 = 5.3% | 0/75 = 0.0% |
| `CBraMod` | 70% of Night 1 | 21/75 = 28.0% | 19/75 = 25.3% | 1/75 = 1.3% |
| `LaBraM` | 5 min | 2/75 = 2.7% | 1/75 = 1.3% | 0/75 = 0.0% |
| `LaBraM` | 30 min | 4/75 = 5.3% | 3/75 = 4.0% | 0/75 = 0.0% |
| `LaBraM` | 70% of Night 1 | 18/75 = 24.0% | 14/75 = 18.7% | 1/75 = 1.3% |
| `universal-brain-base` | 5 min | 3/75 = 4.0% | 2/75 = 2.7% | 0/75 = 0.0% |
| `universal-brain-base` | 30 min | 3/75 = 4.0% | 3/75 = 4.0% | 0/75 = 0.0% |
| `universal-brain-base` | 70% of Night 1 | 15/75 = 20.0% | 13/75 = 17.3% | 0/75 = 0.0% |

So `require_all_class_support=True` cuts the Sleep-EDF gate pass rate from 20-28% to 0-1.3% at 70% of Night 1 (and to 0% at 5 and 30 minutes): in a 5-stage overnight setting the strict multi-class rule almost never certifies a patch, which is the correct fail-closed answer on a short tail-of-night slice.

**Effect of the new default on the published Sleep-EDF `M3` numbers.** Subjects whose patch passed but whose `N1` support was below 3 now stay on `M0`. Mean per-subject macro-F1 of `M3` before -> after (`M0` for reference); intervals were not recomputed:

| encoder | calibration | patches now refused | `M3` macro-F1 before | after | `M0` |
|---|---|---:|---:|---:|---:|
| `CBraMod` | 5 min | 1 | 0.5683 | 0.5717 | 0.5760 |
| `CBraMod` | 30 min | 1 | 0.5525 | 0.5549 | 0.5760 |
| `CBraMod` | 70% of Night 1 | 2 | 0.5846 | 0.5831 | 0.5760 |
| `LaBraM` | 5 min | 1 | 0.5713 | 0.5753 | 0.5802 |
| `LaBraM` | 30 min | 1 | 0.5613 | 0.5645 | 0.5802 |
| `LaBraM` | 70% of Night 1 | 4 | 0.5849 | 0.5814 | 0.5802 |
| `universal-brain-base` | 5 min | 1 | 0.5851 | 0.5889 | 0.6013 |
| `universal-brain-base` | 30 min | 0 | 0.5837 | 0.5837 | 0.6013 |
| `universal-brain-base` | 70% of Night 1 | 2 | 0.6058 | 0.6035 | 0.6013 |

CHB-MIT is unchanged: every one of the 18 patients (17 for `CBraMod`) has at least 3 seizure windows in `certify` (minimum 3: chb06, chb14, chb16), computed from the stored `y_cer` of `results/eng/{ub,cb,lb}_scores_s1`, so the `require_critical_support` default refuses none of them.

### `CBraMod-LeJEPA` (sleep-adapted, `BSD-3-Clause`) on Sleep-EDF

Unlabeled disjoint-channel LeJEPA + `SIGReg` adaptation of `CBraMod` (249 `CinC 2018` sleep + 198 `OpenNeuro` CC0 resting-EEG subjects; no Sleep-EDF or seizure labels). Stored guard result (`lejepa_v2/eval/sleep_guard.json`): `v2 - pretrained` macro-F1 +3.55 pts [+2.48, +4.64] at `M0` (0.576 -> 0.612) and +2.71 pts [+1.37, +4.08] at `M3` (0.585 -> 0.612). Per-stage `v2 - pretrained`, 70% of Night 1 (`scripts/23c_*`; recomputed scores, so the headline there reads +3.55 [+2.46, +4.64] and +2.69 [+1.36, +4.02]):

| stage | `M0` recall | `M3` recall | `M0` F1 | `M3` F1 |
|---|---|---|---|
| W | +0.040 [+0.021, +0.059] | +0.022 [-0.007, +0.050] | +0.041 [+0.028, +0.054] | +0.025 [+0.004, +0.045] |
| N1 | +0.046 [+0.017, +0.075] | +0.033 [-0.000, +0.068] | +0.042 [+0.019, +0.065] | +0.029 [+0.003, +0.055] |
| N2 | +0.013 [-0.009, +0.036] | +0.018 [-0.004, +0.039] | +0.020 [+0.006, +0.034] | +0.019 [+0.006, +0.032] |
| N3 (66 subjects have the stage) | +0.089 [+0.044, +0.138] | +0.035 [-0.034, +0.104] | +0.038 [+0.011, +0.064] | +0.033 [-0.003, +0.068] |
| REM | +0.029 [-0.008, +0.064] | +0.039 [-0.005, +0.084] | +0.037 [+0.013, +0.062] | +0.032 [+0.001, +0.063] |

No stage regresses (no interval is entirely below zero); several per-stage gains are not individually significant (N2, REM, and N3 recall at `M3`). Short calibration is unchanged: `v2` does not remove the 5 / 30 minute `M3` loss (gate pass 2.7% / 6.7%). Scope: in-domain sleep only (`CinC 2018` sleep was in the unlabeled mix); `v2` did not beat pretrained `CBraMod` on seizure cohorts (section 4), so only the sleep bundle is shipped. Part-2 details for the `LeJEPA v2` seizure bar are in section 4.

## 4. Null and negative results

Every study below has a script in `scripts/`, except the two marked *internal archive run*, whose scripts and reports are kept outside this repository (only their stored numbers are quoted); none enters `src/steadystate/`. "Bar" is the pre-registered pass criterion fixed before the first score.

| study | scripts | data | outcome |
|---|---|---|---|
| Siena Scalp EEG external validation (FA4a `CBraMod-LeJEPA` + `concat38` + `B4`, "Arm 3") | `scripts/17_siena_eval.py`, `15a`-`15g` | 14 unseen adults, 47 seizures, 128 h; 5 patients with >= 4 seizures | **Not shown (bar failed).** No event-level cell passes. Only the secondary cross-hospital window AUROC differs (+10.6 pts [+5.6, +16.1]); event-level valid FROC at <= 0.50 FA/h: +0.168 [-0.086, +0.255] (LOSO, all 14), +0.100 [-0.514, +0.600] (5 patients). With 14 and 5 patients the test is under-powered: "not shown", not "shown absent". |
| Helsinki neonatal NICU (Zenodo 4940267) ladder + `LeJEPA v2` | `scripts/18a_helsinki_eval.py`, `18b`, `21a`-`21e` | 79 neonates, 111.8 h; 8 scorable (>= 4 events after 300 s merging) | **Bar 1A: no.** `CBraMod` `M3 - M0` sensitivity +14.0 pts [+3.6, +28.0] but mean FA/h rises 9.0 -> 11.2 and `M3 - M1` is -6.5 pts [-27.2, +11.9]; gate pass 4/8 (`CBraMod`), 2/8 (`LaBraM`). No `FA4a` / Arm 3 variant beats pretrained on LOSO valid FROC. `LeJEPA v2` promotion bar **FAIL** (raw rank below pretrained on Helsinki; 0 of 3 seizure cohorts beat pretrained; Sleep-EDF guard passes). |
| SeizeIT2 behind-the-ear wearable pilot (OpenNeuro ds005873, CC0) | *internal archive run* (not in `scripts/`) | 25 locked evaluation patients (23 scored), 2,016 h | **JEPA candidates negative; the wearable proof passes on one representation only.** On frozen `h_eeg` `M3` beats `M0` and `M1` on valid FROC (both intervals above 0), but the `h_eeg` `M0` head is non-functional (`tau = 0.5` sensitivity 0.001), and the comparison fails on `h_classic`, `h_multi` and `h_jepa`. No multimodal / JEPA candidate beats both `h_eeg` and `h_classic`. Best valid-FROC sensitivity 0.40 at <= 0.50 FA/h; most patients have 1-4 test seizures, so every interval is wide. |
| CinC 2015 ICU false-alarm reduction (Track A) | *internal archive run* (not in `scripts/`) | 750 public training records, 5 alarm types | **FAIL (both branches of the bar).** (a) `M3 - M1` CinC score -0.010 [-0.052, +0.031] (`h_sqi`), -0.033 [-0.074, +0.008] (`h_moment`), -0.012 [-0.052, +0.027] (`h_concat`); gate refused 36-60% of patches. (b) `M4` Mondrian conformal suppresses 34.4% / 39.5% / 29.8% of false alarms (>= 40% required) with true-alarm miss rate 2.0-3.1% (budget 5%, kept in all 27 cells). Absolute CinC scores 0.62-0.74. |
| Other pre-registered negatives (CHB-MIT, Sleep-EDF) | `scripts/07a`-`07c`, `09a`-`09d`, `11`, `13`, `14`, `15a`-`15g`, `22a`-`22c`, `23a`-`23c` | as in the README "What we tried that did not work" | Sequence head (FROC at <= 0.25 FA/h 0.557 -> 0.499 / 0.443), latent-surprise watchdogs, embedding averaging, spectral Procrustes, dense `2 s` stride, zero-training false-alarm defences: all failed their bars. |

Not stored: the warm-started Mondrian run for `LaBraM`, and a pooled "silent miss" number for `CBraMod`; they are not claimed anywhere.

### Appendix: CinC 2018 `HypothesisBridge` (50 open-access PSG records, 44,813 epochs, 73 stage-and-event statements)

`CBraMod` embeddings of 30 s epochs, five subject folds (40 train / 10 test), five random draws of k paired examples, mean +/- sd. Behind a conformal gate (`alpha_target = 0.05`, calibrated on the first 20% of each test subject's epochs; ridge, k = 50) **23.3%** of epochs are handled on the CPU at **88.5%** accuracy (68.6% over all epochs) and 76.7% are escalated.

| method | k pairs | top-1 stage balanced acc | top-5 stage hit | top-5 statement hit | event F1 micro |
|---|---:|---|---|---|---|
| M0 stage head (no text) | all | 0.655 +/- 0.017 |  |  |  |
| bridge ridge | 50 | 0.477 +/- 0.042 | 0.739 +/- 0.045 | 0.488 +/- 0.047 | 0.136 +/- 0.034 |
| bridge RBF | 50 | 0.428 +/- 0.054 | 0.776 +/- 0.070 | 0.538 +/- 0.085 | 0.081 +/- 0.048 |

On the escalated epochs the true stage is inside the top-5 candidate descriptions for 70.2% (ridge) of epochs and the exact statement for 44.6%. The bridge is a ranked candidate retriever, not a classifier replacement: `M0` beats 50-pair top-1 retrieval (0.655 vs 0.477), and respiratory events that are not directly visible in scalp EEG have low event F1.

## 5. Limitations and v0.2 roadmap

- **Small cohorts.** 17-18 CHB-MIT patients (89-125 test seizures), 75 Sleep-EDF subjects, every interval wide. The `tau = 0.5` gains are significant; the equal-budget `M3 - M0` gains are not (section 2).
- **`M0` is trained on labelled seizures.** It is a cross-patient population head (`M0`, zero-shot to the new patient, but trained on other patients' labelled seizures). Its strength differs by encoder (59.3% on `universal-brain-base`, 26.9% on `CBraMod`, 19.3% on `LaBraM` at `tau = 0.5`), which is why the size of the patch gain differs.
- **Integrity model.** `read_patch()` refuses uncertified patches and encoder-id / schema / digest / shape mismatches, and (for files written by this version onward) checks a plain SHA-256 content digest. That is a safety contract and an accidental-corruption check, **not** cryptographic tamper resistance: the file is not signed.
- **Retrospective, public data only.** Nothing was tested prospectively. Research artifact, not a medical device. Retrospective benchmark on public datasets only; not cleared for clinical use.
- **Online ACI assumes immediate per-window label feedback.** Delayed-feedback conformal control is future work. Its 5.0% error is marginal over all windows and leaves 53-62% of strict seizure windows uncovered (section 2), which is why the warm-started per-class Mondrian controller is needed for rare classes.
- **Equal-budget FROC uses an oracle threshold** on the test streams for every arm; it is a like-for-like comparison, not a deployable operating point.
- **Roadmap (v0.2).** (1) Delayed-feedback conformal control. (2) An exact binomial gate test for rare classes with fewer than 20 events (replacing the point-estimate recall-drop limit). (3) A threshold-only `M0` equal-false-alarm comparison (does re-thresholding `M0` alone recover the `M3` gain at the same budget?). (4) A classical band-power baseline next to the foundation encoders. (5) Re-run the 2-seizure mode under the strict-support default.

