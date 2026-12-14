# SteadyState

Certified adaptation of frozen brain foundation models (EEG): a small, fail-closed head patch that is fitted on CPU, checked class by class before it is allowed to replace the global model, and guarded online by conformal risk control.

Adapting a frozen encoder to one patient is cheap, and it can quietly make the rare class worse. A probe that raises overall accuracy can lose the seizures. SteadyState fits the correction, judges it on data it was not fitted on, and **refuses to promote it** if any class regresses. A refused patch falls back to the global model.

This repository is the code and benchmark harness behind our pilot on two frozen encoders and two public EEG datasets. The full numbers, including the ones that did not work, are in [RESULTS-2026-12-10.md](RESULTS-2026-12-10.md).

> **Research code, not a medical device.** The results are retrospective, on public datasets. Nothing here has been tested on patients or cleared for clinical use.

## What is in it

| Piece | File | What it does |
|---|---|---|
| Global head | `src/steadystate/solver.py` | Leave-one-subject-out regularized linear head over the encoder's embeddings (`M0`). |
| Naive probe | `solver.py` | The unweighted per-patient probe the harness compares against (`M1`, `M1s`). It is the failure being guarded against. |
| Anchored patch | `solver.py` | Class-balanced residual correction on the global head, solved on CPU in float64 (`M2`). Optional covariance anchor and multi-layer fusion (`M2b`). |
| Certification gate | `src/steadystate/gate.py` | Per-class non-regression gate on a held-out slice. Fail-closed: a patch that regresses any class is refused (`M3`). Writes a `patch.safetensors` with a manifest. |
| Online conformal control | `src/steadystate/conformal.py` | Adaptive conformal inference (Gibbs and Candès) with a target miscoverage rate, plus a per-class (Mondrian) variant that abstains instead of guessing (`M4`). |
| Patch loader | `src/steadystate/math_core.py` | `read_patch()` re-checks the manifest and refuses anything that does not match. |
| Splits | `src/steadystate/splits.py` | Forward-in-time fit / select / certify / test slices with a 60 s guard gap. |
| Event scoring | `src/steadystate/events.py` | Event-level sensitivity and false alarms per hour. |

The patch file follows Listening Post's `decision-head-patch` format, so a patch fitted here can be read by the same loader.

## Install

Python 3.11 or newer.

```bash
git clone https://github.com/ListeningPost/steadystate
cd steadystate
pip install -e ".[dev]"
python -m pytest -q
```

Extracting embeddings needs the extras and a GPU:

```bash
pip install -e ".[extract]"
pip install git+https://github.com/facebookresearch/universal-brain
```

## Quickstart (no data, no GPU)

```bash
python scripts/02_run_benchmark.py --synthetic-smoke --out-dir results/smoke
python scripts/03_plot_figures.py --results-dir results/smoke
```

On synthetic data this runs the whole `M0` to `M4` ladder in under ten seconds, checks that `read_patch()` refuses a rejected patch, computes subject-level paired bootstrap confidence intervals, and writes three figures and a `summary.json` to `results/smoke/`.

## Use on your own encoder

SteadyState operates on any frozen encoder's embeddings (`h`: `[N, D]`) and labels (`y`: `[N]`):

```python
from steadystate import (
    AdaptiveConformalRiskController,
    CertificationPolicy,
    certify_patch,
    compute_anchor_stats,
    fit_anchored_patch,
    fit_global_head,
    read_patch,
    save_patch_safetensors,
)

# 1. Fit frozen population head (M0) and reference covariance on other subjects
global_head = fit_global_head(h_ref, y_ref, n_classes=2)
anchor = compute_anchor_stats(h_ref)

# 2. Fit an anchored, class-balanced residual patch on CPU (M2)
patch = fit_anchored_patch(
    global_head.logits(h_fit), h_fit, y_fit,
    n_classes=2, anchor=anchor, critical_classes=(1,),
)

# 3. Judge on a chronological held-out certify slice and write fail-closed safetensors (M3)
cert = certify_patch(
    global_head.predict_proba(h_cert),
    patch.predict_proba(global_head.logits(h_cert), h_cert),
    y_cert,
    n_classes=2,
    option_keys=("background", "seizure"),
    policy=CertificationPolicy(critical_classes=(1,), max_critical_class_recall_drop=0.01),
)
save_patch_safetensors(
    "patch.safetensors", patch, cert,
    encoder_id="my-encoder", encoder_sha256="0" * 64,
    option_keys=("background", "seizure"), subject_id="sub01", dataset="eeg",
)

# 4. Load fail-closed (raises Refused if cert.passed is False or provenance mismatches)
verified = read_patch("patch.safetensors", expected_encoder_id="my-encoder")

# 5. Guard online under drift with Adaptive Conformal Inference (M4)
aci = AdaptiveConformalRiskController(alpha_target=0.05, gamma=0.01)
aci.calibrate(verified.predict_proba(global_head.logits(h_cert), h_cert), y_cert)
stream = aci.evaluate_stream(verified.predict_proba(global_head.logits(h_test), h_test), y_test, critical_classes=(1,))
```

## Reproducing the pilot

Embeddings are extracted once from the frozen encoders and cached. Everything after that runs on CPU.

```bash
# 1. embeddings (GPU box): --encoder universal-brain | labram, --dataset sleep-edf | chb-mit
python scripts/01_extract_embeddings.py --encoder universal-brain --dataset chb-mit --out-dir data/embeddings

# 2. the M0 to M4 ablation with paired subject-level bootstrap CIs
python scripts/02_run_benchmark.py \
  --embeddings-dir data/embeddings/universal-brain/chb-mit \
  --out-dir results/ub_chb_mit

# 3. figures
python scripts/03_plot_figures.py --results-dir results/ub_chb_mit

# 4. the results write-up, from the summary.json of each run
#    reads the run directories named in RUNS at the top of the script;
#    STEADYSTATE_RESULTS (and STEADYSTATE_RESULTS_LABRAM) point it at yours
python scripts/05_results_markdown.py
```

`scripts/04_warmstart_mondrian.py` runs the cohort-warm-started per-class conformal variant. `scripts/06a_fit_scores.py` and `06b_levers.py` are the seizure alarm engineering, and `07a`, `07b` and `07c` the sequence-head experiment. The pre-registered selection rules are in each script's docstring. `scripts/run_extraction.sh <encoder> <dataset> <out-dir>` repeats step 1 at low priority a few shards at a time, so GPU memory is returned between rounds. CHB-MIT extraction reads a local copy of the recordings (about 42 GB, `--raw-dir`).

Data are the Sleep-EDF and CHB-MIT recordings from the PhysioNet open-data mirror (`aws s3 sync --no-sign-request s3://physionet-open/...`, about 20 times faster than physionet.org). Nothing in `data/` or `results/` is committed.

## What the pilot found

![SteadyState pilot summary on CHB-MIT epilepsy EEG](figures/pilot_summary.png)

Two frozen encoders (`facebook/universal-brain-base`, `LaBraM`), CHB-MIT epilepsy EEG (18 patients with four or more seizures, 125 events, 421.6 h) and Sleep-EDF (75 subjects, night 1 to night 2). Intervals are paired bootstrap 95% over subjects. Sensitivity is event-level.

**The naive probe does lose the rare class.** On CHB-MIT with `universal-brain-base`, the unweighted per-patient probe drops event sensitivity from 0.593 to 0.363 (`M1 - M0` -0.230 [-0.468, -0.002]).

**The certified patch helps on seizures, at a cost in false alarms.**

| CHB-MIT | `M0` global head | `M3` certified patch | `M3 - M0` sensitivity | gate pass rate |
|---|---|---|---|---|
| `universal-brain-base` | 0.593 | 0.817 | +0.225 [+0.067, +0.408] | 66.7% (6 of 18 refused) |
| `LaBraM` | 0.193 | 0.611 | +0.417 [+0.244, +0.594] | 83.3% (3 of 18 refused) |

False alarms per hour rise with the patch (`universal-brain-base` 0.39 to 0.85, `M3 - M0` +0.456 [-0.261, +1.353]; `LaBraM` 0.25 to 1.52, +1.278 [+0.162, +2.733]). The interval on the first is not conclusive.

**Conformal control holds its target, and cohort warm-starting fixes small-sample abstention.** At alpha 0.05 the online controller's set miscoverage is 0.050 against 0.084 for static split conformal (`universal-brain-base`, CHB-MIT). Cold-start class-conditional (Mondrian) control covers the seizure class strictly but abstains on 64.6% to 71.2% of windows because 17 of 18 patients have fewer than 20 certify seizure windows. Seeding the seizure score buffer from strictly out-of-fold reference subjects (`scripts/04_warmstart_mondrian.py`, `alpha_sz = 0.15`) cuts abstention more than 4x to **15.5%** at **99.7%** seizure-event coverage (against 34.9% on the unpatched global head).

**A runtime watchdog contains post-certification alarm storms.** Under the 60 s re-paged alarm definition (`scripts/06b_levers.py`), a causal alarm-rate watchdog (`K = 2`) that falls back to `M0` at `tau = 0.5` cuts worst-case patient false alarms nearly 4x (8.31 to 2.30 FA/h, mean 1.05 to 0.57 FA/h) while retaining 75.1% event sensitivity.

**On Sleep-EDF the gate mostly refuses.** With the default calibration budget only 20% (`universal-brain-base`) and 24% (`LaBraM`) of subjects pass the primary gate, and `M3 - M0` macro-F1 is +0.005 with an interval that includes zero. With 30 or 5 minutes of calibration the naive probe loses about 0.45 to 0.5 macro-F1, and the gate passes 2.7% to 5.3% of subjects and keeps the global head for the rest. That is the intended behaviour, and also the limit: the patch does not help where there is too little calibration data to certify it.

**A sequence head did not meet the bar.** A causal 64 s sequence head did not reach the pre-registered target of 80% sensitivity at 0.25 false alarms per hour or less (best 0.557 on the valid FROC). The dense-stride and `CBraMod` runs that were conditional on it were not done.

## Caveats

Read these before quoting any number. The full list is in [RESULTS-2026-12-10.md](RESULTS-2026-12-10.md).

- **Forward-in-time splits.** Each slice is later than the one before it, with a 60 s guard. Hyperparameters are chosen on a `select` slice that is not the `certify` slice the gate and conformal calibration read. CHB-MIT patients with fewer than four seizures are skipped and listed in `summary.json`.
- **Feature standardization.** Raw encoder outputs carry a few huge constant dimensions. The benchmark z-scores embeddings with the other subjects' mean and standard deviation before L2 normalization. A deployed patch needs those reference statistics shipped with it, and they are **not yet part of the signed artifact**.
- **LaBraM on bipolar recordings.** LaBraM was pretrained on referenced electrodes. Sleep-EDF and CHB-MIT are bipolar, so each channel is mapped to its first electrode, which is an approximation. Sleep-EDF is resampled from 100 Hz to 200 Hz.
- **Alarm definition.** Event scoring uses a re-paged alarm (the clinician is paged again at most every 60 s). The older merged definition scored a stream that is positive everywhere as one alarm and is kept only for continuity.
- **Small per-patient support.** 17 of 18 CHB-MIT patients have fewer than 20 seizure windows in the certify slice, so per-class conformal results are noisy.
- **Footprint figure.** It shows measured CPU fit times and patch size. No LoRA fine-tuning time is drawn, because none was measured for these encoders.

## Next steps

The pilot established where fail-closed CPU patching works and where the open bottlenecks sit. Planned follow-up work focuses on five technical milestones:

- **Closing the false-alarm gap on permissive encoders.** Evaluate MIT/Apache-2.0 backbones (`CBraMod`, `BIOT`, and multi-scale temporal encoders) with denser overlapping strides (2–4 s) and self-supervised artifact disentanglement across multi-center retrospective corpora (adding Temple TUSZ alongside CHB-MIT and Sleep-EDF), targeting >= 80% event sensitivity at <= 0.20 mean FA/h (<= 1.5 worst patient) under strict LOSO chronological splits.
- **Zero-event and few-shot calibration.** Lift the >= 4 seizures-per-patient requirement (which excluded 6 of 24 CHB-MIT patients) using hierarchical Empirical-Bayes prior shrinkage and similarity-weighted cohort pooling, so calibration initializes safely from normal baseline data alone (0-shot and 1-shot) and tightens progressively as rare events arrive without silent regressions.
- **Coupled runtime drift control and finite-sample risk bounds.** Formalize a two-stage fail-closed runtime controller coupling strict-support physiological-cycle certification, online Adaptive Conformal Inference (ACI), and a causal surprise / alarm-rate fallback circuit breaker that preserves long-run class-conditional coverage under abrupt post-certification shift (targeting <= 5% marginal and <= 10% rare-class event miscoverage across 24+ hour streams, worst-case FA/h <= 1.5, and abstention <= 15%).
- **Self-contained signed artifacts.** Bundle the reference z-score statistics (`mean`, `std`) and warm-started conformal calibration state inside `patch.safetensors` so `read_patch()` verifies and reproduces exact preprocessing without external state.
- **Cross-domain generalization beyond biosignals.** Run the identical sub-second CPU solver, strict-support gate, and pooled online conformal controller on non-neuro non-stationary rare-event telemetry (industrial anomaly and cybersecurity event streams) to verify encoder- and domain-agnostic generality.

## Licences

This code is MIT, see [LICENSE](LICENSE). Pretrained checkpoints keep their own licences: `facebook/universal-brain-base` is CC BY-NC 4.0 (non-commercial) and is used here for benchmarking only; `braindecode/labram-pretrained` is BSD-3-Clause. Sleep-EDF and CHB-MIT are distributed under their PhysioNet terms.

## Contributing

Issues and pull requests are welcome. Run `python -m pytest -q` and the synthetic smoke run before opening one. A change that alters a reported number should update [RESULTS-2026-12-10.md](RESULTS-2026-12-10.md) by regenerating it with `scripts/05_results_markdown.py` (see its `RUNS` table for the run directories it reads), not by editing it by hand.
