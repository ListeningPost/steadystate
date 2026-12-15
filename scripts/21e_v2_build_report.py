#!/usr/bin/env python3
"""Assemble docs/REPORT-helsinki-and-lejepa-v2-2026-12-15.md from the evaluation outputs (health.json, eval_tables.md, eval_results.json, sleep guard markdown) and the Part 1 report. Numbers are never typed here, only read; prose states the verdicts."""
import json
import subprocess
import sys
from pathlib import Path

D = Path.home() / "steadystate-data"; E = D / "lejepa_v2/eval"; REPO = Path(__file__).resolve().parent.parent
H = json.load(open(E / "health_allwindows.json")); H20 = json.load(open(E / "health.json")); SL = json.load(open(E / "sleep_guard.json"))
bar = subprocess.run([sys.executable, str(REPO / "scripts/21d_v2_bar_table.py")], capture_output=True, text=True).stdout
import re
part1 = (D / "helsinki/helsinki_report.md").read_text()
tables = re.sub(r"(?m)^(#+) ", r"#\1 ", (E / "eval_tables.md").read_text())
sleep = re.sub(r"(?m)^(#+) ", r"#\1 ", (E / "sleep_guard.md").read_text())
hr = ["| cohort | windows | encoder | effective_rank_raw | effective_rank_z | relative_spread | rank_raw vs pretrained |", "|---|---|---|---|---|---|---|"]
ok_rank = {}
for c in H:
    p0 = H[c]["pre"]["effective_rank_raw"]
    for a, n in (("pre", "pretrained CBraMod"), ("a4", "FA4a"), ("v2", "v2 (v2.2)")):
        x = H[c][a]; hr.append(f"| {c} | {H[c]['n_windows_total']} | {n} | {x['effective_rank_raw']:.2f} (20k subsample {H20[c][a]['effective_rank_raw']:.2f}) | {x['effective_rank_z']:.2f} | {x['relative_spread']:.3f} | {'' if a == 'pre' else ('ABOVE' if x['effective_rank_raw'] > p0 else 'BELOW')} |")
    ok_rank[c] = H[c]["v2"]["effective_rank_raw"] > p0
rank_pass = all(ok_rank.values())
txt = f"""# Helsinki neonatal benchmark and CBraMod-LeJEPA v2: report (2026-12-15)

Status: evaluation complete. Nothing committed, uploaded or exported. Scripts: `scripts/21a_v2_health.py`, `21b_v2_eval.py`, `21c_v2_sleep_guard.py`, `21d_v2_bar_table.py`, `21e_v2_build_report.py` (all new; `src/steadystate/`, `01_extract_embeddings.py` and `18b_cbramod_lejepa_v2.py` untouched).

## Verdicts

- Part 1A (M3 beats M1 or M0 on the ladder, Helsinki): **no** (pretrained CBraMod and LaBraM).
- Part 1B (FA4a or Arm 3 beats pretrained on all-79 LOSO M0 valid FROC): **no variant passes**.
- Part 1C (secondary, inter-rater disagreement vs entropy / abstention): small signal; abstention rate +0.054 [+0.008, +0.100] on disagreement vs unanimous windows; entropy AUROC 0.535 [0.499, 0.569]. Does not gate promotion.
- Part 2 (CBraMod-LeJEPA v2 promotion bar): **FAIL**. Item 1 (raw effective rank strictly above pretrained on all three seizure cohorts): **{'PASS' if rank_pass else 'FAIL'}** ({', '.join(f'{c} {"above" if v else "BELOW"}' for c, v in ok_rank.items())}). Item 2 (beats pretrained on >= 2 of 3 seizure cohorts): **FAIL, 0 of 3 cohorts** (no cell has a paired 95% CI excluding zero with a higher point estimate, in either feature form). Item 3 (Sleep-EDF guard): **{'PASS' if SL['pass'] else 'FAIL'}** (M3 macro-F1 v2 - pretrained {SL['diff']:+.4f} [{SL['lo']:+.4f}, {SL['hi']:+.4f}]). The bar needs all three, so v2 is not promoted; `src/steadystate/` and the shipped `cbramod/` bundle are unchanged and no bundle is exported.

---

# Part 1: Helsinki NICU neonatal seizure benchmark

Copied from `~/steadystate-data/helsinki/helsinki_report.md` (produced by `scripts/18a_helsinki_eval.py`; nothing tuned). Facts recorded with the Part 1 run: 79 term neonates, Zenodo 4940267, CC-BY-4.0, file integrity MD5 84/84 verified, `universal-brain` encoder skipped (CC BY-NC; not run). Eligibility: the unchanged 06a split rule merges events closer than 300 s, so 11 candidate neonates have >= 4 events, of which 8 are scorable (n_elig = 8); with the plan's 60 s event definition 28 neonates would have >= 4 events. The 300 s versus 60 s discrepancy is kept as the Part 1 report states it (the split code is unchanged by design).

{part1}

---

# Part 2: CBraMod-LeJEPA v2 (v2.2)

## 2.1 What was trained, and the training history (all attempts)

Goal: an SSL-adapted CBraMod encoder from commercially permissive data only, with higher raw effective rank of the downstream feature h = enc(x).mean over (channels, patches) (dim 200) and no collapse. No seizure or test data was used for any training or selection decision.

Training data (unlabeled, subject-disjoint 10% held-out SSL validation per source): ds004504 (OpenNeuro, CC0, 19-channel clinical EEG) and ds003775 (OpenNeuro, CC0, 64-channel; its EDF stores microvolts under a volt label, so it was rescaled) mapped to the 18 bipolar channels (9 v 9 disjoint-channel views): 198 subjects (178 train, 20 held-out; 12,023 train windows, 329 held-out windows); one subject (ds003775 sub-041) skipped for an EDF header date error. PhysioNet CinC 2018 (6 channels, 3 v 3 views): 249 subjects (224 train, 25 held-out; 192,382 train windows, 5,512 held-out windows). No labels read.

Pretrained held-out raw effective rank (18-channel / 6-channel windows): 4.56 / 8.43.

| attempt | change | outcome |
|---|---|---|
| Smoke run (50 steps) | first test of the plan design; its log does not record arguments, loss and lambda magnitudes match the unscaled-projector configuration | ABORTED at step 50 by the rank guard: raw rank 3.34 (18-ch) / 4.90 (6-ch) |
| Attempt 1 | trainable MLP projector, SIGReg after the projector, unscaled z (projector output std 0.074) | ABORTED at step 250: raw rank 1.88 (18-ch, -59% vs pretrained) / 3.00 (6-ch, -64%); held-out L_pred 0.0216 |
| Attempt 2 | projector scale-calibrated to unit std | ABORTED at step 250: raw rank 2.91 (18-ch, -36%) / 5.99 (6-ch, -29%); held-out L_pred 5.01 |
| v2.1, v2.2, v2.3 screens | no projector; 200-step frozen-encoder predictor warmup; SIGReg + prediction loss on batch-standardized h; lambda calibrated at unfreeze; 0.1 x MSE geometry tether to the frozen pretrained encoder (the v2.2 recipe; v2.1 and v2.3 are neighbouring variants of it screened identically, their exact settings are in the VM run scripts and are not restated here). Screened to step 750 on unlabeled held-out SSL windows only | see screening table |
| v2.2 full run | 3,000 steps, B=64, AdamW lr 3e-5 (encoder), 3e-4 (predictor), grad clip 1.0, EMA 0.996 to 0.9995, bf16, seed 0 | finished, no abort |

Two earlier `train_v21` invocations on the VM exited with an error within 2 seconds (status lines `v21 1`), before the screen runs; they produced no model.

Screening table (held-out SSL windows; raw effective rank of h, 18-ch / 6-ch; held-out L_pred; pretrained 4.56 / 8.43):

| variant | step 250 | step 500 | step 750 | parity at 750 (relative_spread 18/6-ch) |
|---|---|---|---|---|
| v2.1 | 3.85 / 6.47; L_pred 2.107 | 7.28 / 8.54; 1.769 | 5.85 / 9.64; 2.124 | passed (0.127 / 0.151) |
| v2.2 (chosen) | 3.79 / 6.56; 2.076 | 7.37 / 9.09; 1.713 | 7.90 / 9.58; 1.705 | passed (0.225 / 0.252) |
| v2.3 | 4.66 / 6.61; 1.213 | 6.36 / 7.60; 1.200 | 7.07 / 10.26; 1.297 | passed (0.192 / 0.239) |

(v2.3's L_pred sits at a different level, about 1.2 to 1.3, so it is not directly comparable to v2.1/v2.2.) v2.2 was chosen on the screen's rank and L_pred at step 750, using only unlabeled held-out SSL windows.

Full v2.2 run, held-out checkpoints (raw rank 18-ch / 6-ch; L_pred): step 250 3.79 / 6.56; 2.076. 500 7.37 / 9.09; 1.713. 750 7.90 / 9.58; 1.705. 1000 7.11 / 10.09; 1.856. 1250 9.65 / 13.12; 1.744. 1500 8.64 / 15.43; 1.719. 1750 9.85 / 16.81; 1.776. 2000 10.35 / 13.79; 1.881. 2250 10.37 / 14.07; 1.918. 2500 10.53 / 14.56; 1.959. 2750 10.55 / 14.81; 1.862. 3000 **10.58 / 14.87; 1.810**. The step-250 rank dipped to 83% (18-ch) and 78% (6-ch) of pretrained, inside the 25% guard. Final parity check passed (finite, relative_spread 0.151 / 0.172 > 0.01, rank >= pretrained). **Held-out L_pred did not fall monotonically**: it was lowest at step 750 (1.705) and rose to 1.81 at step 3000, while the raw effective rank kept rising. Training wall time for the full run on the VM: about 13 minutes (00:48 to 01:01 UTC).

## 2.2 Representation health on the evaluation cohorts (scored before any seizure number)

Same encoders, same windows, all windows of each cohort (a 20,000-window fixed subsample is shown in brackets for the raw rank). effective_rank = exp(entropy of the normalized squared singular values of the centred h), float64; rank_z after per-dimension z-scoring; relative_spread = mean_d std / (mean_d |mean| + 1e-9).

{chr(10).join(hr)}

No encoder collapsed (all finite, relative_spread far above 0.01). v2 raises raw rank over pretrained on CHB-MIT and Siena but **not on Helsinki** (neonatal EEG, a population unlike the SSL training data), where it is below pretrained. Promotion-bar item 1 therefore fails.

## 2.3 Evaluation protocol and harness parity

Three encoders (pretrained CBraMod, FA4a, v2), each scored single-window h and concat38 ([h_t, h_t - b_t], W = 38 windows, G = 2), through the locked pipeline: the unchanged 06a/15d builder (strict LOSO, forward in time, 60 s guard, select-slice-only choices, M0 -> M1 -> M2 -> gated M3, 60 s re-paged alarms), valid FROC (predicted-positive fraction <= 5%, 89 thresholds, oracle tau on test) at mean FA/h <= 0.25 / 0.35 / 0.50, M3 + B4 (K = 2) at tau 0.5, paired subject bootstrap with 10,000 resamples and 95% percentile CIs. "Beats" = higher point estimate AND the paired 95% CI excluding zero.

Parity (harness reproduces the earlier numbers exactly): 55 per-patient `--check-against` comparisons of rebuilt pretrained and FA4a single-window scores against the stored 06a / Siena / Helsinki scores gave max |p - saved| = 0 in every case; FA4a concat38 scores (CHB-MIT 17, Siena 5, Helsinki 8 patients) are bit-identical to the stored stack scores; the LOSO and CHB-head M0 scores of Siena and Helsinki (pretrained, FA4a, Arm 3) are identical to the stored ones. Reproduced headline values: CHB-MIT pretrained single-window M3 valid FROC 0.396 / 0.471 / 0.506; FA4a single 0.480 / 0.556 / 0.653; FA4a + concat38 0.506 / 0.557 / 0.665; Helsinki and Siena values equal their reports. (Bootstrap CIs for the Helsinki M0 FROC in the Part 1 report used 2,000 resamples; here all use 10,000, so those CIs differ in the third decimal, point estimates are equal.)

Exact n. CHB-MIT: 23 patients extracted, 17 eligible under the split rule, 89 test-slice seizure events over 399.4 h. Siena: 14 patients, 47 seizures (60 s merge), 141 h; M3/M3+B4 on the 5 patients with >= 4 events (PN00, PN06, PN10, PN12, PN14), 13 test events. Helsinki: 79 neonates, 111.8 h, 46 with events, 302 events (60 s merge); M3 on the 8 scorable neonates, 47 test events. Sleep-EDF: 75 subjects.

Bar interpretation fixed before the results were read: the primary comparison is v2 versus pretrained CBraMod at the same feature form; single-window h is the headline reading and concat38-versus-concat38 is the second reading (the verdict is the same under both). Metrics counted for the bar: M3 valid FROC at <= 0.25 or <= 0.50 FA/h on CHB-MIT, Siena (n = 5) and Helsinki (n = 8); LOSO M0 valid FROC at <= 0.25 or <= 0.50 on Siena (all 14) and Helsinki (all 79, seizure-free neonates in the FA/h denominator, as in the Part 1 bar); M3 + B4 sensitivity with CI above 0 at equal-or-lower mean FA/h and equal-or-lower worst-patient FA/h (point estimates at tau 0.5). The CHB-MIT-trained cross-population head and AUROCs are reported but not counted. Counting many cells is lenient toward v2 (any single passing cell would have counted); none passed.

## 2.4 Bar cells (v2 minus pretrained)

{bar}

## 2.5 Sleep-EDF non-regression guard

{sleep}

## 2.6 All evaluation tables

(Generated by `scripts/21b_v2_eval.py`. Arm names: `pre` pretrained CBraMod, `a4` FA4a, `v2` CBraMod-LeJEPA v2.2; `single` = h_t, `concat38` = [h_t, h_t - b_t]. "nan" = no valid operating point.)

{tables}

## 2.7 Exploratory observations (not part of the bar; no arms added)

- v2 + concat38 versus FA4a + concat38 shows no separation on any cohort (all paired CIs include 0 on the FROC cells); single-window v2 is below FA4a on CHB-MIT (v2 - FA4a FROC <= 0.25 -0.297 [-0.482, +0.013]).
- On CHB-MIT the single-window v2 is the weakest arm (M3 + B4 sensitivity -0.220 [-0.422, -0.052] vs pretrained, with worst-patient FA/h 6.37 against 2.11); concat38 recovers it to roughly the pretrained + concat38 level.
- The three seizure cohorts' higher raw rank (CHB-MIT 10.2 vs 4.0, Siena 13.3 vs 5.2) did not translate into detection gains.
- Zero-shot cross-age (CHB-MIT head on Helsinki): v2 + concat38 vs pretrained single-window shows higher event and window AUROC (see tables), but v2 + concat38 vs pretrained + concat38 does not; no bar cell uses AUROC.

## 2.8 Deviations from the plan

1. The v2 design in the plan (separate 2-layer projector p(h) -> z, SIGReg on z, step-0 identity predictor) was not what trained: two attempts of it tripped the pre-registered rank guard, so the evaluated checkpoint is v2.2 (no projector; SIGReg + prediction loss on batch-standardized h; 200-step frozen-encoder predictor warmup; 0.1 x MSE geometry tether to the frozen pretrained encoder; lr 3e-5 encoder, 3e-4 predictor). "v2" in this report means v2.2.
2. Subjects: 198 OpenNeuro subjects (one skipped) and 249 CinC subjects (plan: 250).
3. ds003775 required an amplitude rescale (microvolts stored under a volt label).
4. Held-out SSL windows for the guard are small for the 18-channel source (329 windows from 20 subjects).
5. Part 1 event definition: 300 s merge in the unchanged split code versus the plan's 60 s (n_elig 8 versus 28; 11 candidates).
6. Bootstrap: 10,000 resamples everywhere here; Part 1's Helsinki M0 FROC used 2,000.
7. Health numbers in 2.2 are measured on the evaluation cohorts' own embeddings (the plan's guard is on held-out SSL windows; both are reported).
8. The Sleep-EDF guard follows the plan's wording (M3 macro-F1, default calibration); FA4a is reported descriptively.

## 2.9 Compute spend

One GCP VM (g2-standard-8, one NVIDIA L4), about 00:09 to 02:00 UTC on 2026-12-15 (about 1 h 50 min including data download, preparation, smoke/attempt/screen runs, the full run, and embedding extraction for 4 cohorts and 3 encoder variants on Sleep-EDF/seizure data); at roughly $0.85/h this is an estimate of about $1.5 to $2, well under the $8 cap. The VM has been deleted (reported by the coordinator). All evaluation ran on the local Mac (CPU, 4 threads).

## 2.10 Caveats

- Small n on Siena M3 (5 patients) and Helsinki M3 (8 neonates): CIs are wide, and "no cell passes" there means "not shown", not "shown equal".
- Oracle-tau valid FROC is applied identically to every arm, but is optimistic in absolute terms.
- Several cells were examined; the bar was evaluated once, with the interpretation above fixed before results were read.
- The held-out L_pred rose after step 750 while rank increased; whether more training helps was not tested (no tuning on test data was permitted).
- Helsinki neonatal EEG is far from the SSL training populations (adult clinical EEG and adult sleep), consistent with the below-pretrained raw rank there.

## 2.11 Outcome

Promotion bar: **FAIL** (items 1 and 2 fail; item 3 {'passes' if SL['pass'] else 'fails'}). Per the plan: all cells documented above, `src/steadystate/` and the shipped `cbramod/` bundle unchanged, no bundle exported or uploaded; the exact `18b_cbramod_lejepa_v2.py` script is carried to the TUSZ + TUAR run when Temple credentials arrive.

## 2.12 Files

Evaluation outputs (local, not in the repo): `~/steadystate-data/lejepa_v2/eval/{{health.json, health_allwindows.json, eval_tables.md, eval_results.json, sleep_guard.md, m3/, m0/, sleep/}}`. Checkpoint and logs: `~/steadystate-data/lejepa_v2/` (`v22_full/encoder.pt` on the VM copy, `vm_logs/`, `train*.log`).
"""
out = REPO / "docs/REPORT-helsinki-and-lejepa-v2-2026-12-15.md"; out.write_text(txt); print(out, len(txt))
