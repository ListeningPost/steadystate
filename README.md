# SteadyState

**Fail-closed sub-second CPU calibration, rare-event collapse protection, and online conformal risk control for frozen foundation encoders.**

Zero-shot, Meta's 85M **`facebook/universal-brain-base`** missed **40.7%** of real epileptic seizures (`59.3%` event sensitivity). Standard per-patient linear probing made it **worse** — dropping sensitivity to **`36.3%`** (`−23.0 pts`, 95% CI `[−46.8, −0.2]`) and **erasing seizure detection to `0%` in 6 of 18 patients**.

**SteadyState recovers those missed events on a laptop CPU in under a second** (`<1 MB` signed `safetensors` patch, zero raw signal leaving the device): lifting event sensitivity to **`81.7%`** on `universal-brain-base` (`+22.5 pts` over zero-shot, `+45.5 pts` over standard probing), **`72.1%`** on 4.9M commercially permissive **`CBraMod`** (`+45.2 pts`), and **`61.1%`** on **`LaBraM`** (`+41.7 pts`) — while automatically **refusing to promote** any patch that regresses a rare class or lacks testable support.

![SteadyState pilot summary across three EEG foundation encoders](figures/pilot_summary.png)

> **Research code, not a medical device.** All results are retrospective on public PhysioNet datasets (157 human subjects across CHB-MIT, Sleep-EDF, CinC 2018, and Siena Scalp EEG). Nothing here has been tested prospectively on patients or cleared for clinical use.

---

## Headline findings (3 encoders, 3 datasets, 143 human subjects)

All splits are strictly **leave-one-subject-out (LOSO)** and **forward in time** with a 60 s guard gap; hyperparameters are chosen on a `select` slice separate from the `certify` slice the gate and conformal controller read. Intervals are paired subject-level bootstrap 95% CIs (10,000 resamples). Full numbers — including every negative result — live in [RESULTS-2026-12-10.md](RESULTS-2026-12-10.md) (`universal-brain-base` and `LaBraM`) and [RESULTS-2026-12-14-cbramod.md](RESULTS-2026-12-14-cbramod.md) (`CBraMod`, fusion, CinC 2018 bridge).

### 1. Rare-event recovery across three independent brain encoders (CHB-MIT epilepsy, 421.6 h)

| Frozen encoder | Licence / size | `M0` global head | `M1` naive probe | **`M3` certified patch** | **`M3 − M0` sensitivity (95% CI)** | Gate pass | **`M3 + B4` watchdog (60 s re-paged)** |
|---|---|---:|---:|---:|---|---:|---|
| `universal-brain-base` | CC BY-NC / 85M | `59.3%` | `36.3%` | **`81.7%`** | **`+22.5 pts [+6.7, +40.8]`** | `66.7%` (12/18) | **`75.1%` at `0.57 FA/h`** (max `2.30`) |
| `CBraMod` *(17 patients\*)* | **BSD-3 / 4.9M** | `26.9%` | `35.3%` | **`72.1%`** | **`+45.2 pts [+23.5, +66.9]`** | `76.5%` (13/17) | **`64.9%` at `0.59 FA/h`** (`−70%` FA/h) |
| `LaBraM` | **BSD-3 / 5.8M** | `19.3%` | `25.6%` | **`61.1%`** | **`+41.7 pts [+24.4, +59.4]`** | `83.3%` (15/18) | **`55.0%` at `0.60 FA/h`** (`−66%` FA/h) |

*\*`chb12` is excluded from `CBraMod` because no single bipolar channel pair appears in every recording file for that patient.*

- **Silent rare-event collapse is real:** On `universal-brain-base`, standard unweighted linear probing (`M1`) lost `−23.0 pts` of event sensitivity (`−9.8 pts` macro-F1) and wiped detection to `0%` in 6 of 18 patients. SteadyState `M3` beat `M1` by **`+45.5 pts [+22.1, +69.5]`** on `universal-brain-base`, **`+36.8 pts [+3.4, +66.4]`** on `CBraMod`, and **`+35.5 pts [+6.6, +61.9]`** on `LaBraM`.
- **Honest false-alarm trade-off + `B4` storm control:** Patching increases raw false alarms (merged FA/h: `0.39 -> 0.85` on `universal-brain`, `0.21 -> 1.34` on `CBraMod`, `0.25 -> 1.52` on `LaBraM`). Under the strict 60 s re-paged alarm metric (`scripts/06b_levers.py`), a causal alarm-rate watchdog (`B4`, `K = 2`, fallback to `M0` at `tau = 0.5`) cuts false alarms **46%–70%** across all three encoders to a consistent **`0.57–0.60 FA/h`** and cuts worst-case post-certification alarm storms nearly **4x** (`8.31 -> 2.30 FA/h` worst patient on `universal-brain`).

### 2. Online conformal control & 4x lower clinician review burden under drift

- **Marginal drift control (`alpha = 0.05`):** Online Adaptive Conformal Inference (ACI) holds **`5.0%`** empirical miscoverage on CHB-MIT (vs. **`8.4%`** static drift) and **`4.7%–4.8%`** on Sleep-EDF Night 2 (vs. **`6.3%–9.1%`** static).
- **Fixing small-sample Mondrian collapse:** 17 of 18 CHB-MIT patients have fewer than 20 seizure windows in `certify`, so cold per-patient Mondrian control degenerates to **`64.6%–71.2%`** abstention. Seeding the seizure score buffer from strictly out-of-fold reference subjects (`scripts/04_warmstart_mondrian.py`, `alpha_sz = 0.15`) cuts abstention **>4x to `15.5%`** at **`99.7%`** seizure-event coverage (**2.25x lower** than `34.9%` on the unpatched global head).

### 3. Blocking short-window collapse on overnight sleep staging (Sleep-EDF, 75 two-night subjects)

- Calibrating on only the first **5 or 30 minutes** of Night 1 causes naive probing (`M1`) to lose **`−0.44` to `−0.51` macro-F1** across all three encoders because deep sleep (`N3`) and `REM` have not yet occurred.
- SteadyState's fail-closed gate refuses **93%–97%** of those uncertifiable fits and preserves `M0` (blocking the collapse). With full Night-1 calibration (70%), `CBraMod` `M3` gains **`+2.4 pts [+0.8, +4.1]`** recall on the hardest rare stage (`N1`) and `LaBraM` gains **`+2.8 pts [+1.1, +4.8]`**, while most subjects stay safely on `M0` (20%–28% pass rate).
- **Sleep-adapted `CBraMod-LeJEPA` (`BSD-3-Clause`):** Unlabeled disjoint-channel LeJEPA + `SIGReg` spectral whitening (249 `CinC 2018` sleep + 198 `OpenNeuro CC0` resting-EEG subjects) un-collapses `CBraMod`'s final layer (`h_last > layer 1`) and lifts Sleep-EDF macro-F1 by **`+3.55 pts [+2.46, +4.64]`** at `M0` (`0.576 → 0.612`) and **`+2.69 pts [+1.36, +4.02]`** at `M3` (`0.585 → 0.612`), with zero per-stage regressions (`W`, `N1`, `N3` significant at `M0`). *(Scope: in-domain sleep only — `CinC 2018` sleep was in its unlabeled SSL mix, and it did not beat pretrained `CBraMod` on seizure cohorts, so only `sleep-edf-staging/` is shipped under `cbramod-lejepa/`.)*

### 4. Selective CPU triage + text hypotheses for LLM escalation (CinC 2018, 50 subjects, 44,813 epochs)

- On 50 open-access PhysioNet/CinC 2018 clinical PSGs (73 distinct multi-event sleep + arousal/apnea statements, 5-fold subject CV), **`M0` + SteadyState conformal (`alpha = 0.05`)** handles **`23.3%`** of epochs directly on CPU at **`88.5%` accuracy** (`+20 pts` over overall `68.6%`, zero LLM call).
- On the **`76.7%`** escalated epochs, an optional 50-pair **`HypothesisBridge`** (`src/steadystate/bridge.py`) retrieves the true stage inside the top-5 candidate descriptions **`70.2%–77.6%`** of the time (`53.8%` exact multi-event statement hit with RBF) for a local LLM or clinician to weigh. *(It is a ranked candidate retriever, not a classifier replacement: `M0` beats 50-pair top-1 retrieval `0.655` vs. `0.477`, and respiratory events not directly visible in scalp EEG have low event F1 `0.136`.)*

---

## Quickstart: load a reference bundle in 3 lines

```bash
pip install listeningpost-steadystate

# Optional raw-waveform adapters (steadystate.encoders):
# pip install "listeningpost-steadystate[biosignal]"   # EEG (MNE + CBraMod / LaBraM)
# pip install "listeningpost-steadystate[timeseries]"  # Multivariate time series (MOMENT-1-base)
```

Core dependencies are `numpy`, `scipy`, `torch`, `safetensors`, `matplotlib`, and `huggingface-hub`; heavy encoder packages (`mne`, `braindecode`, `momentfm`) are optional and lazily imported.

Pre-built reference bundles (population `M0` head, `(ref_mean, ref_std)` z-score stats, `C_anchor`, and out-of-fold Mondrian warm-start buffers — `<5 MB`, derived weights only, never raw recordings) are hosted on Hugging Face:

One model repository, **`listeningpost/steadystate-eeg`** (top-level `license: other`), with a folder per encoder. **The licence differs by folder:**

| Folder | Encoder | Tasks / contents | Licence |
|---|---|---|---|
| `cbramod/` | CBraMod (4.9M) | `chb-mit-seizure/`, `sleep-edf-staging/` | BSD-3-Clause, commercially permissive |
| `cbramod-lejepa/` | CBraMod-LeJEPA (4.9M) | `encoder.safetensors` + `sleep-edf-staging/` *(sleep only)* | BSD-3-Clause, commercially permissive |
| `labram/` | LaBraM (5.8M) | `chb-mit-seizure/`, `sleep-edf-staging/` | BSD-3-Clause, commercially permissive |
| `universal-brain/` | universal-brain-base (85M) | `chb-mit-seizure/`, `sleep-edf-staging/` | CC BY-NC 4.0, research and non-commercial use only |

An interactive 3-tab Alarm-Fatigue Cockpit (CHB-MIT epilepsy stream replay, CinC 2015 ICU cardiac alarm triage, and CinC 2018 `HypothesisBridge` escalation) lives in the Space [`listeningpost/steadystate`](https://huggingface.co/spaces/listeningpost/steadystate).

```python
from steadystate import SteadyStateHead

head = SteadyStateHead.from_pretrained("listeningpost/steadystate-eeg", subfolder="cbramod/chb-mit-seizure")
patch, cert = head.adapt(h_fit, y_fit, h_cert, y_cert, out_path="patch.safetensors")  # sub-second CPU fit, fail-closed
guard = head.make_conformal(mondrian=True)  # warm-started from out-of-fold reference scores
```

*Note: each published bundle's `M0` head is fitted on the whole reference cohort for use on **new** subjects; all benchmark numbers above were measured strictly leave-one-subject-out.*

---

## Use on your own frozen encoder

SteadyState works on any frozen encoder's embeddings (`h`: `[N, D]`) and integer labels (`y`: `[N]`):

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

# 3. Judge on a later chronological certify slice and write fail-closed safetensors (M3)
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

### Optional: retrieve candidate text hypotheses (`HypothesisBridge`)

When SteadyState escalates an abstained window to a person or a local LLM, `HypothesisBridge` aligns frozen embeddings to a domain text corpus from a small set of paired examples (dual-kernel ridge or Gaussian RBF, float64 NumPy, fails closed with `Refused`):

```python
from steadystate import HypothesisBridge

bridge = HypothesisBridge.fit(h_paired, text_embs_paired, corpus_texts=texts, corpus_embs=text_embs, h_pool=h_pool)
hyps = bridge.hypotheses(h_new, top_k=5)           # [(text, cosine), ...], distinct texts, best first
print(HypothesisBridge.format_context(hyps[0]))    # "Candidate descriptions ... are hypotheses, not certainties"
```

### Optional: raw-waveform adapters (`steadystate.encoders`)

Skip EDF montage, resampling, long-file segmenting, and NaN sensor-dropout boilerplate with the thin optional wrappers (`[biosignal]` for EEG, `[timeseries]` for general waveforms):

```python
from steadystate.encoders import embed_eeg, embed_timeseries

eeg = embed_eeg("recording.edf", encoder="cbramod", montage="bipolar18")        # or "cbramod-lejepa" / "labram"
ts  = embed_timeseries(x_nct, fs=250.0, encoder="moment-base")                  # handles >50% NaN channel dropout cleanly
```

---

## What we tried that did *not* work (pre-registered negative & exploratory results)

We pre-registered kill bars for tempting upgrades; every arm below failed its bar and was **kept out of the shipped library**:

- **Causal 64 s GRU sequence head + CPU artifact features (`07a`–`07c`):** Overfit on 15 training patients — FROC sensitivity at `<= 0.25 FA/h` fell from `55.7%` (single-window linear `M3`) to `49.9%` (GRU) and `44.3%` (GRU + artifact features).
- **Self-supervised latent surprise (`JEPA-Pred`) & closed-form `Ridge-AR` watchdogs (`09b`):** No latent surprise arm beat reactive `B4` (`0.751 / 0.57 FA/h`); neural `JEPA-Pred` tied closed-form `Ridge-AR`; instantaneous surprise spiked during real seizures (`0.74–0.85` AUROC); and plain predictive entropy (`H(p)`) beat every latent surprise signal on error detection (`0.904` CHB-MIT, `0.777` Sleep-EDF vs. `0.52–0.54`).
- **Causal embedding-space averaging (`09a`):** Short causal averaging (`avg2` / EWMA) gave no robust paired win across encoders and strides (`+0.023 [-0.022, +0.073]` on `universal-brain` at `tau = 0.5`; `−0.022 [-0.138, +0.107]` on `LaBraM`).
- **0-shot top-`k` spectral Wasserstein Procrustes alignment (`09c`):** Hurt Sleep-EDF (`−0.11` to `−0.12` macro-F1 on 5–30 min Wake-heavy prefixes) and gave zero CHB-MIT AUROC lift over raw `M0`.
- **Multi-encoder fusion (`LaBraM + CBraMod`, `11_fuse_encoders.py`):** Delivered a real **`+0.020` macro-F1** lift on Sleep-EDF (`[+0.009, +0.031]` vs. `CBraMod`, `[+0.010, +0.029]` vs. `LaBraM`), but gave no seizure sensitivity gain on CHB-MIT (`−0.131 [-0.359, +0.096]` vs. `CBraMod`). Documented in `RESULTS`, not shipped as a bundle.
- **Dense `2 s` overlapping stride + persistence (`13_dense_persistence.py`) & frozen `Signal-JEPA`:** Re-extracting `CBraMod` at a `2 s` hop lowered valid-FROC sensitivity at `<= 0.25 FA/h` (`0.396 -> 0.310` for selected `2-of-2`, `0.290` stride-only). Frozen `braindecode/signal-jepa` (`3.46M`, motor-imagery pretrained) scored `0.000` valid-FROC sensitivity on CHB-MIT and `+0.001` macro-F1 on Sleep-EDF.
- **Zero-training false-alarm defenses:** Test-time channel/time verification (`LOCO-1`, `Split-2`, `Time-Min`), deterministic rail/EMG signal-quality gates (hard rail gating dropped `17–26` real high-amplitude seizure events; soft `M0` fallback erased the FA gain), and standalone causal local-baseline displacement (`h_t - b_t`) all failed their pre-registered bars across encoders.
- **Good-View Disjoint-Channel LeJEPA (`CBraMod-LeJEPA`) + Siena external validation:** Self-supervised disjoint-channel prediction + spectral whitening on unlabeled CinC 2018 doubled pretrained `CBraMod`'s effective rank (`10.8 -> 20.8`) and produced a statistically significant cross-hospital window AUROC gain on 14 unseen adult Siena Scalp EEG patients (`+10.6 pts [+5.6, +16.1]`; LOSO `+4.3 pts [+1.1, +8.3]`). However, the combined Arm 3 stack (`FA4a + concat38 + B4`) failed its pre-registered event-level FROC/FA bar on Siena (`n = 5` patients with `>= 4` seizures), so it remains exploratory and is not shipped in `src/steadystate/`.

---

## What is in the library

| Piece | File | What it does |
|---|---|---|
| Global head & patch solvers | `src/steadystate/solver.py` | LOSO global head (`M0`), naive probes (`M1`, `M1s`), and anchored class-balanced float64 L-BFGS-B residual patch (`M2`, `M2b`). |
| Fail-closed certification gate | `src/steadystate/gate.py` | Per-class non-regression gate (`M3`) + `safetensors` manifest writer (`decision-head-patch/1` & `/2`). |
| Fail-closed patch loader | `src/steadystate/math_core.py` | `read_patch()` verifies certification, provenance, shapes, positivity, and finiteness; raises `Refused` otherwise. |
| Reference bundle & Hub loader | `src/steadystate/hub.py` | `SteadyStateHead.from_pretrained()` / `save_pretrained()`, `adapt()`, and warm-started `make_conformal()`. |
| Online conformal control | `src/steadystate/conformal.py` | Marginal Online ACI and cohort-warm-started per-class Mondrian conformal control (`M4`). |
| Text hypothesis bridge | `src/steadystate/bridge.py` | Optional float64 dual-kernel Ridge / RBF bridge (`HypothesisBridge`) for LLM escalation on abstained windows. |
| Raw-waveform adapters | `src/steadystate/encoders.py` | Lazy-imported `embed_eeg()` (`CBraMod`/`LaBraM`) and `embed_timeseries()` (`MOMENT-1-base`) with representation health checks. |
| Chronological splits & events | `src/steadystate/splits.py`, `events.py` | Forward-in-time `fit / select / certify / test` splits (60 s guard) and 60 s re-paged event-level scoring. |

---

## Local development & 10-second smoke test (no data, no GPU)

Python 3.11 or newer:

```bash
git clone https://github.com/ListeningPost/steadystate
cd steadystate
pip install -e ".[dev]"
python -m pytest -q

# Runs the full M0 -> M4 ladder on synthetic data, checks fail-closed refusal, and plots 3 figures
python scripts/02_run_benchmark.py --synthetic-smoke --out-dir results/smoke
python scripts/03_plot_figures.py --results-dir results/smoke
```

## Reproducing the full pilot

Embeddings are extracted once from frozen encoders on a GPU (`pip install -e ".[extract]"`). Everything after extraction runs on CPU.

```bash
# 1. Extract embeddings (--encoder universal-brain | cbramod | labram, --dataset chb-mit | sleep-edf)
python scripts/01_extract_embeddings.py --encoder cbramod --dataset chb-mit --out-dir data/embeddings

# 2. Run M0 -> M4 ablation with paired subject-level bootstrap 95% CIs
python scripts/02_run_benchmark.py --embeddings-dir data/embeddings/cbramod/chb-mit --out-dir results/cb_chb_mit

# 3. Warm-started Mondrian, B4 watchdog, and CinC 2018 bridge benchmark
python scripts/04_warmstart_mondrian.py ...
python scripts/06a_fit_scores.py ... && python scripts/06b_levers.py ...
python scripts/10_cinc2018_bridge.py prepare --raw-dir data/cinc2018 --out-dir data/cinc2018_emb
python scripts/10_cinc2018_bridge.py eval --emb-dir data/cinc2018_emb --report results/cinc_report.md
```

Public EEG recordings are fetched from the PhysioNet AWS Open Data mirror (`aws s3 sync --no-sign-request s3://physionet-open/...`). Nothing in `data/` or `results/` is committed.

## Caveats

Read these before quoting any number (full details in [RESULTS-2026-12-10.md](RESULTS-2026-12-10.md)):

- **Forward-in-time splits & exclusions.** Every slice is strictly later than the previous one with a 60 s guard. CHB-MIT patients with fewer than 4 seizures (6 of 24) are excluded from supervised splits and listed in `summary.json`; `chb12` is excluded from `CBraMod` (no bipolar pair present in all files).
- **Feature standardization.** Raw encoder outputs contain large constant dimensions. Patches written via `SteadyStateHead.adapt()` bundle `(h_mu, h_inv_sd)` (`hNorm: "zscore_l2"`, schema `decision-head-patch/2`) so `read_patch()` reproduces preprocessing without external state.
- **Montages.** `CBraMod` consumes native bipolar channels; `LaBraM` was pretrained on referenced electrodes so bipolar channels are mapped to their first electrode (an approximation).
- **Alarm definition.** Event scoring uses a 60 s re-paged alarm (`events.py`); the legacy merged definition is kept only for continuity in `RESULTS`.
- **Small per-patient support.** 17 of 18 CHB-MIT patients have `<20` seizure windows in `certify`, which is why cold Mondrian abstains heavily and cohort warm-starting is required.

## Next steps

Planned follow-up work focuses on four open technical milestones:

- **Closing the false-alarm gap on permissive encoders.** Scale Good-View self-supervised representation purification (`LeJEPA` / spectral whitening) and multi-scale temporal encoders (`BIOT`, `REVE`) onto larger multi-center clinical seizure and artifact corpora (such as Temple `TUSZ` + `TUAR`), targeting `>= 80%` sensitivity at `<= 0.20` mean FA/h (`<= 1.5` worst patient) on adequately powered external cohorts under strict LOSO chronological splits.
- **Zero-event and few-shot calibration.** Lift the `>= 4` seizures-per-patient floor via hierarchical Empirical-Bayes prior shrinkage and similarity-weighted cohort pooling so calibration initializes safely from normal baseline recordings alone (0-shot / 1-shot) with zero silent regressions.
- **Coupled runtime drift control and finite-sample bounds.** Formalize a two-stage fail-closed runtime controller coupling physiological-cycle certification, online ACI, and automatic fallback preserving long-run class-conditional coverage over 24+ hour drift streams (`<= 5%` marginal and `<= 10%` rare-class miscoverage, `<= 1.5` worst-case FA/h, `<= 15%` abstention).
- **Cross-domain generalization beyond biosignals.** Validate the identical sub-second CPU solver, strict-support gate, and warm-started online conformal controller on non-neuro non-stationary rare-event telemetry (industrial sensor anomaly and cybersecurity event streams).

## Licences

- **SteadyState code:** Apache License 2.0 ([LICENSE](LICENSE)).
- **Pretrained third-party checkpoints (keep their own licences):**
  - `braindecode/cbramod-pretrained`: **BSD-3-Clause**
  - `braindecode/labram-pretrained`: **BSD-3-Clause**
  - `facebook/universal-brain-base`: **CC BY-NC 4.0 (Non-Commercial)** — used for open scientific benchmarking only
  - `sentence-transformers/all-MiniLM-L6-v2` (used in `10_cinc2018_bridge.py`): **Apache-2.0**
- **Public datasets:** CHB-MIT, Sleep-EDF Expanded, PhysioNet/CinC Challenge 2018, and Siena Scalp EEG are distributed under their PhysioNet Open Access terms; no recordings are redistributed here.

## Contributing

Issues and pull requests are welcome. Run `python -m pytest -q` and the `--synthetic-smoke` benchmark before opening one. Changes affecting reported numbers should regenerate [RESULTS-2026-12-10.md](RESULTS-2026-12-10.md) via `scripts/05_results_markdown.py` rather than hand-editing.
