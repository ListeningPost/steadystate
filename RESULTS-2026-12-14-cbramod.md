# SteadyState: CBraMod, encoder fusion and the HypothesisBridge (2026-12-14)

Addendum to `RESULTS-2026-12-10.md`, same protocol: forward-in-time splits with a 60 s guard, leave-one-subject-out, paired bootstrap 95% CIs over subjects (10,000 resamples), 60 s re-paged alarms. **Research artifact, not a medical device. Retrospective benchmark on public datasets only; not cleared for clinical use.**

## CBraMod (`braindecode/cbramod-pretrained`, 4.9M parameters, BSD-3-Clause)

Frozen encoder, 200-d pooled embedding, 200 Hz, 0.3 to 35 Hz band-pass. CBraMod was pretrained on TUEG, not on CHB-MIT or Sleep-EDF. Weights pinned at revision `20102c9bf86fe1112e9d0542b33315bd0c5bbc94`.

**CHB-MIT: 17 patients, 89 events, 399.4 h.** chb12 is excluded: no CBraMod electrode pair is present in every one of its files. The other two encoders were run on 18 patients; every paired comparison between encoders below uses the 17 common patients.

| method | event sensitivity | FA/h |
|---|---|---|
| M0 global head | 0.269 | 0.208 |
| M1 naive per-patient probe | 0.353 | 1.223 |
| M1s standalone probe | 0.294 | 1.406 |
| M2 anchored patch, ungated | 0.806 | 1.772 |
| M3 certified (primary gate) | 0.721 | 1.335 |

| comparison | event sensitivity | FA/h | macro-F1 |
|---|---|---|---|
| M3 - M0 | +0.452 [+0.235, +0.669] | +1.127 [+0.044, +2.618] | +0.080 [-0.001, +0.155] |
| M3 - M1 | +0.368 [+0.034, +0.664] | +0.111 [-1.492, +1.509] | +0.082 [+0.023, +0.147] |
| M1 - M0 | +0.084 [-0.205, +0.366] | +1.015 [-0.143, +2.405] | -0.002 [-0.062, +0.058] |

The primary gate passed 13 of 17 patients (76.5%); rejected: chb03, chb04, chb08, chb13. Online ACI set miscoverage 0.050 against 0.068 for static split conformal (alpha 0.05). The certified patch gains sensitivity over the population head, at a false-alarm cost whose interval excludes zero (+1.127 [+0.044, +2.618]).

**Watchdog (60 s re-paged alarms, tau 0.5, `scripts/06a_fit_scores.py` + `scripts/11b_compare_runs.py`).** The causal alarm-rate watchdog `B4` (K = 2) takes the certified patch from 0.721 sensitivity at 1.99 false alarms per hour (worst patient 19.11) to 0.649 at 0.59 (worst patient 2.11). The pooled-threshold chain from `scripts/06b_levers.py` is in the run output (`levers_cb_s1.md`).

**Cohort-warm-started Mondrian (`scripts/04_warmstart_mondrian.py`).** Ran on CBraMod (17 patients). The marginal ACI does not hold its seizure-class level (seizure miscoverage 0.675); the cold class-conditional controller holds it by abstaining on 81.7% of windows; warm-starting at a_sz = 0.15 brings seizure miscoverage to 0.045 with abstention 0.73.

**Sleep-EDF: 75 subjects, night 1 to night 2, critical class N1.**

| calibration budget | gate pass rate | M3 - M0 macro-F1 | M1 - M0 macro-F1 | M3 - M0 N1 recall |
|---|---|---|---|---|
| default (70% of night 1) | 28.0% | +0.009 [-0.000, +0.018] | -0.013 [-0.038, +0.010] | +0.024 [+0.008, +0.041] |
| 30 min | 6.7% | -0.023 [-0.047, -0.005] | -0.437 [-0.464, -0.410] | +0.024 [+0.002, +0.053] |
| 5 min | 2.7% | -0.008 [-0.020, +0.000] | -0.484 [-0.508, -0.457] | -0.002 [-0.006, +0.000] |

As with the other encoders the gate mostly refuses with a short calibration budget, and the macro-F1 gain at the default budget is not distinguishable from zero.

## Fusion of LaBraM and CBraMod (concatenated embeddings, no new extraction)

Concatenation of the two encoders' embeddings window for window (`scripts/11_fuse_encoders.py`); each block reaches the solver at unit variance per coordinate through the existing leave-one-subject-out z-score. Pre-registered rule: keep fusion only if the paired 95% interval is cleanly above zero. Fused minus single, CHB-MIT on the 17 common patients, Sleep-EDF on 75 subjects:

| comparator | CHB-MIT M3 sensitivity | CHB-MIT M3 FA/h | Sleep-EDF M3 macro-F1 | Sleep-EDF M3 N1 recall |
|---|---|---|---|---|
| CBraMod | -0.131 [-0.359, +0.096] | -1.104 [-3.680, +0.557] | +0.020 [+0.009, +0.031] | +0.029 [+0.004, +0.056] |
| LaBraM | -0.057 [-0.226, +0.097] | -1.002 [-2.349, -0.011] | +0.020 [+0.010, +0.029] | +0.020 [-0.000, +0.041] |

Fusion gives a small, consistent Sleep-EDF macro-F1 gain and no seizure-sensitivity gain. **It does not meet the rule on seizures, so no fused bundle is released.**

## HypothesisBridge on CinC 2018 (optional text-hypothesis layer)

CBraMod embeddings of 30 s epochs from 50 CinC 2018 training records (PhysioNet open access; six EEG derivations, 44,813 epochs, 73 distinct stage-and-event statements). Five folds of subjects (40 train, 10 test), five random draws of k paired examples, MiniLM text embeddings (`sentence-transformers/all-MiniLM-L6-v2`, Apache-2.0). Mean ± sd over folds and draws.

| method | k pairs | top-1 stage balanced acc | top-5 stage hit | top-5 statement hit | event F1 micro | event F1 macro |
|---|---|---|---|---|---|---|
| M0 stage head (no text) | all | 0.655 ± 0.017 | | | | |
| bridge ridge | 10 | 0.398 ± 0.075 | 0.659 ± 0.067 | 0.399 ± 0.078 | 0.131 ± 0.041 | 0.063 ± 0.016 |
| bridge ridge | 25 | 0.445 ± 0.056 | 0.713 ± 0.060 | 0.449 ± 0.067 | 0.144 ± 0.038 | 0.073 ± 0.020 |
| bridge ridge | 50 | 0.477 ± 0.042 | 0.739 ± 0.045 | 0.488 ± 0.047 | 0.136 ± 0.034 | 0.071 ± 0.018 |
| bridge RBF | 10 | 0.327 ± 0.071 | 0.686 ± 0.134 | 0.402 ± 0.153 | 0.090 ± 0.071 | 0.035 ± 0.026 |
| bridge RBF | 25 | 0.376 ± 0.064 | 0.762 ± 0.085 | 0.510 ± 0.104 | 0.090 ± 0.068 | 0.039 ± 0.030 |
| bridge RBF | 50 | 0.428 ± 0.054 | 0.776 ± 0.070 | 0.538 ± 0.085 | 0.081 ± 0.048 | 0.039 ± 0.023 |

The bridge ranks candidates; it does not beat the plain stage head on top-1. Behind a conformal gate (alpha_target 0.05, calibrated on the first 20% of each test subject's epochs; ridge, k = 50), 23.3% of epochs are handled directly at 0.885 accuracy (0.686 over all epochs) and 76.7% are escalated, with the true stage among the top-5 hypotheses for 70.2% of the escalated epochs and the exact statement for 44.6% (over those whose statement is in the corpus). Statement hit is over held-out epochs whose exact statement occurs in the training corpus (99.9% of test epochs).

## Things we tried that did not help (CPU-only, pre-registered)

Full tables: the internal Track A report. In brief, on CHB-MIT and Sleep-EDF with `universal-brain-base` and LaBraM:

- **Surprise-averaged scores** (average the last two windows' scores before thresholding). `universal-brain-base`, tau 0.5, versus single-window M3: sensitivity +0.023 [-0.022, +0.073]. A matched-0.25-false-alarms variant, added after seeing the first results, gave +0.053 [+0.011, +0.102] on sensitivity with a false-alarm interval of [-0.647, +1.100]; it is suggestive only, and the arm picked by the rule changes with the reference subsample. LaBraM: no interval above zero.
- **JEPA-style predictive surprise as a watchdog signal.** No arm beat `B4` (best surprise arm 0.766 sensitivity at 0.60 FA/h against 0.751 at 0.57 for `B4`); the predictor behaved like a ridge autoregression. Entropy was the best single error detector (Sleep-EDF AUROC 0.777 LaBraM, 0.761 universal-brain).
- **Spectral Procrustes alignment** of covariances across subjects. AUROC unchanged (-0.000), CHB-MIT sensitivity -0.288 [-0.469, -0.125], Sleep-EDF macro-F1 lower by 0.11 to 0.12 than raw features.

None of these is in the library. `B4` and `steadystate-bundle/1` are unchanged.
