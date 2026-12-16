"""Model cards and licence text for the staged Hugging Face repos (used by 08_export_hf_bundle.py).

The numbers are copied from the repository README results tables (paired bootstrap 95% over subjects, leave-one-subject-out). Nothing here is measured on the bundles themselves: a bundle is fitted on the WHOLE reference
cohort, so the pilot numbers describe the method, not the bundle (see "What the bundle is, and is not").
"""

from __future__ import annotations

DISCLAIMER = "**Research artifact, not a medical device. Retrospective benchmark on public datasets only; not cleared for clinical use.**"

ENC = {
    "universal-brain": {
        "repo": "listeningpost/steadystate-eeg-universal-brain", "dir": "universal-brain",
        "title": "universal-brain-base",
        "base_model": "facebook/universal-brain-base",
        "license": "cc-by-nc-4.0",
        "dim": 768,
        "cohort": {"chb_patients": 18, "events": 125, "hours": "421.6", "low_support": 17, "sleep_subjects": 75},
        "license_note": "The encoder `facebook/universal-brain-base` is released under CC BY-NC 4.0 (non-commercial). These bundles are derived from its embeddings and carry the same licence: research and non-commercial use only. The SteadyState code is Apache-2.0.",
        "chb": {
            "rows": [
                ("M0 global head", "0.593", "0.390"),
                ("M1 naive per-patient probe", "0.363", "0.933"),
                ("M1s standalone probe", "0.302", "0.670"),
                ("M2 anchored patch, ungated", "0.857", "1.567"),
                ("M3 certified (primary gate)", "0.817", "0.846"),
            ],
            "deltas": [("M3 - M0", "+0.225 [+0.067, +0.408]", "+0.456 [-0.261, +1.353]", "+0.047 [-0.009, +0.103]"), ("M3 - M1", "+0.455 [+0.221, +0.695]", "-0.086 [-1.386, +1.162]", "+0.146 [+0.074, +0.222]"), ("M1 - M0", "-0.230 [-0.468, -0.002]", "+0.542 [-0.416, +1.666]", "-0.098 [-0.171, -0.029]")],
            "gate": "The primary gate passed 66.7% of patients (12 of 18). Rejected: chb03, chb04, chb05, chb12, chb13, chb24.",
            "conformal": "Online ACI set miscoverage 0.050 against 0.084 for static split conformal (alpha 0.05).",
        },
        "sleep": {
            "rows": [("default (70% of night 1)", "20.0%", "+0.005 [-0.002, +0.013]", "-0.020 [-0.043, +0.003]", "+0.023 [-0.001, +0.050]"), ("30 min", "4.0%", "-0.018 [-0.040, +0.000]", "-0.446 [-0.472, -0.420]", "+0.004 [-0.007, +0.019]"), ("5 min", "4.0%", "-0.016 [-0.037, +0.000]", "-0.509 [-0.533, -0.484]", "-0.009 [-0.025, +0.000]")],
        },
    },
    "labram": {
        "repo": "listeningpost/steadystate-eeg-labram", "dir": "labram",
        "title": "LaBraM",
        "base_model": "braindecode/labram-pretrained",
        "license": "bsd-3-clause",
        "dim": 200,
        "cohort": {"chb_patients": 18, "events": 125, "hours": "421.6", "low_support": 17, "sleep_subjects": 75},
        "license_note": "The encoder `braindecode/labram-pretrained` is released under BSD-3-Clause, and these bundles are released under the same licence. The SteadyState code is Apache-2.0.",
        "chb": {
            "rows": [
                ("M0 global head", "0.193", "0.245"),
                ("M1 naive per-patient probe", "0.256", "1.151"),
                ("M1s standalone probe", "0.250", "0.859"),
                ("M2 anchored patch, ungated", "0.729", "2.411"),
                ("M3 certified (primary gate)", "0.611", "1.523"),
            ],
            "deltas": [("M3 - M0", "+0.417 [+0.244, +0.594]", "+1.278 [+0.162, +2.733]", "+0.091 [+0.049, +0.135]"), ("M3 - M1", "+0.355 [+0.066, +0.619]", "+0.372 [-1.534, +2.224]", "+0.089 [+0.039, +0.143]"), ("M1 - M0", "+0.063 [-0.188, +0.316]", "+0.906 [-0.199, +2.387]", "+0.002 [-0.024, +0.029]")],
            "gate": "The primary gate passed 83.3% of patients (15 of 18). Rejected: chb03, chb12, chb24.",
            "conformal": "Online ACI set miscoverage 0.050 against 0.056 for static split conformal (alpha 0.05).",
        },
        "sleep": {
            "rows": [("default (70% of night 1)", "24.0%", "+0.005 [-0.004, +0.013]", "-0.017 [-0.040, +0.006]", "+0.028 [+0.011, +0.048]"), ("30 min", "5.3%", "-0.019 [-0.039, -0.003]", "-0.456 [-0.481, -0.431]", "+0.011 [-0.002, +0.030]"), ("5 min", "2.7%", "-0.009 [-0.023, +0.000]", "-0.488 [-0.512, -0.464]", "-0.002 [-0.007, +0.000]")],
        },
    },
    "cbramod": {
        "repo": "listeningpost/steadystate-eeg-cbramod", "dir": "cbramod",
        "title": "CBraMod",
        "base_model": "braindecode/cbramod-pretrained",
        "license": "bsd-3-clause",
        "dim": 200,
        "cohort": {"chb_patients": 17, "events": 89, "hours": "399.4", "low_support": 16, "sleep_subjects": 75},
        "license_note": "The encoder `braindecode/cbramod-pretrained` is released under BSD-3-Clause, and these bundles are released under the same licence. The SteadyState code is Apache-2.0. CBraMod was pretrained on the Temple University Hospital EEG Corpus (TUEG); it was not pretrained on CHB-MIT or Sleep-EDF.",
        "chb": {
            "rows": [
                ("M0 global head", "0.269", "0.208"),
                ("M1 naive per-patient probe", "0.353", "1.223"),
                ("M1s standalone probe", "0.294", "1.406"),
                ("M2 anchored patch, ungated", "0.806", "1.772"),
                ("M3 certified (primary gate)", "0.721", "1.335"),
            ],
            "deltas": [("M3 - M0", "+0.452 [+0.235, +0.669]", "+1.127 [+0.044, +2.618]", "+0.080 [-0.001, +0.155]"), ("M3 - M1", "+0.368 [+0.034, +0.664]", "+0.111 [-1.492, +1.509]", "+0.082 [+0.023, +0.147]"), ("M1 - M0", "+0.084 [-0.205, +0.366]", "+1.015 [-0.143, +2.405]", "-0.002 [-0.062, +0.058]")],
            "gate": "The primary gate passed 76.5% of patients (13 of 17). Rejected: chb03, chb04, chb08, chb13. chb12 is excluded from the CBraMod run: no CBraMod electrode is present in every one of its files (17 patients evaluated, against 18 for the other two encoders).",
            "conformal": "Online ACI set miscoverage 0.050 against 0.068 for static split conformal (alpha 0.05).",
        },
        "sleep": {
            "rows": [("default (70% of night 1)", "28.0%", "+0.009 [-0.000, +0.018]", "-0.013 [-0.038, +0.010]", "+0.024 [+0.008, +0.041]"), ("30 min", "6.7%", "-0.023 [-0.047, -0.005]", "-0.437 [-0.464, -0.410]", "+0.024 [+0.002, +0.053]"), ("5 min", "2.7%", "-0.008 [-0.020, +0.000]", "-0.484 [-0.508, -0.457]", "-0.002 [-0.006, +0.000]")],
        },
    },
    "cbramod-lejepa": {
        "repo": "listeningpost/steadystate-eeg-cbramod-lejepa", "dir": "cbramod-lejepa",
        "title": "CBraMod-LeJEPA (sleep)",
        "base_model": "braindecode/cbramod-pretrained + Good-View LeJEPA SSL",
        "license": "bsd-3-clause",
        "dim": 200,
        "cohort": {"chb_patients": 0, "events": 0, "hours": "0", "low_support": 0, "sleep_subjects": 75},
        "license_note": "Derived from `braindecode/cbramod-pretrained` (BSD-3-Clause) via unlabeled self-supervised LeJEPA adaptation on OpenNeuro `ds004504` (CC0 1.0), OpenNeuro `ds003775` (CC0 1.0), and PhysioNet/CinC 2018 (ODC-By v1.0). Released under BSD-3-Clause. The SteadyState code is Apache-2.0.",
        "chb": None,
        "sleep": {
            "vs_pretrained": [
                ("M0 global head", "0.5760", "0.6115", "+0.0355 [+0.0246, +0.0464]"),
                ("M3 certified (70% night 1)", "0.5846", "0.6115", "+0.0269 [+0.0136, +0.0402]"),
            ],
            "per_stage": [
                ("Wake", "+0.040 [+0.021, +0.059]", "+0.022 [-0.007, +0.050]", "+0.041 [+0.028, +0.054]", "+0.025 [+0.004, +0.045]"),
                ("N1 (critical)", "+0.046 [+0.017, +0.075]", "+0.033 [-0.000, +0.068]", "+0.042 [+0.019, +0.065]", "+0.029 [+0.003, +0.055]"),
                ("N2", "+0.013 [-0.009, +0.036]", "+0.018 [-0.004, +0.039]", "+0.020 [+0.006, +0.034]", "+0.019 [+0.006, +0.032]"),
                ("N3 (n = 66)", "+0.089 [+0.044, +0.138]", "+0.035 [-0.034, +0.104]", "+0.038 [+0.011, +0.064]", "+0.033 [-0.003, +0.068]"),
                ("REM", "+0.029 [-0.008, +0.064]", "+0.039 [-0.005, +0.084]", "+0.037 [+0.013, +0.062]", "+0.032 [+0.001, +0.063]"),
            ],
        },
    },
}

PHYSIONET = """## Data and attribution

The bundles are fitted on embeddings of two public PhysioNet datasets. **No recordings, no per-window embeddings and no per-subject data are redistributed here**: only fitted weights and summary statistics of the reference cohort.

- **CHB-MIT Scalp EEG Database** (paediatric scalp EEG with seizure annotations; cases chb01 to chb24), Shoeb, A. H., *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*, PhD thesis, Massachusetts Institute of Technology, 2009. Distributed by PhysioNet.
- **Sleep-EDF Database Expanded** (75 subjects, two nights each, sleep staging), Kemp, B., Zwinderman, A. H., Tuk, B., Kamphuisen, H. A. C., Oberye, J. J. L., *Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG*, IEEE Transactions on Biomedical Engineering 47(9), 1185-1194, 2000. Distributed by PhysioNet.
- **PhysioNet/Computing in Cardiology Challenge 2018** (*You Snooze, You Win*; 249 unlabeled training PSGs used in `cbramod-lejepa/` SSL; ODC-By v1.0), Ghassemi, M. M. et al., *You Snooze, You Win: the PhysioNet/Computing in Cardiology Challenge 2018*, Computing in Cardiology 2018, Computational Clinical Neurophysiology Laboratory and Clinical Data Animation Center at Massachusetts General Hospital.
- **OpenNeuro `ds004504`** (CC0 1.0; unlabeled resting EEG used in `cbramod-lejepa/` SSL; `doi:10.18112/openneuro.ds004504`), Miltiadous, A. et al., *A Dataset of Scalp EEG Recordings of Alzheimer's Disease, Frontotemporal Dementia and Healthy Subjects from Routine EEG*, Data 8(6), 95, 2023.
- **OpenNeuro `ds003775`** (CC0 1.0; unlabeled resting EEG used in `cbramod-lejepa/` SSL; `doi:10.18112/openneuro.ds003775`), Hatlestad-Hall, C., Rygvold, T. W., & Andersson, S., *BIDS-structured resting-state electroencephalography (EEG) data extracted from an experimental paradigm*, Data in Brief 45, 108647, 2022.
- Goldberger, A. L. et al., *PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals*, Circulation 101(23), e215-e220, 2000.

All datasets are used under their respective open licences; please cite them if you build on these bundles."""

CITATION = """## Citation

```bibtex
@software{steadystate2026,
  author  = {{Listening Post}},
  title   = {SteadyState: Fail-Closed CPU Calibration and Online Conformal Risk Control for Frozen Foundation Encoders},
  year    = {2026},
  url     = {https://github.com/ListeningPost/steadystate},
  license = {Apache-2.0}
}
```"""


def _enc_caveat(enc: str) -> str:
    if enc == "labram":
        return "- LaBraM was pretrained on referenced electrodes; the bipolar recordings here are mapped to each channel's first electrode, an approximation."
    if enc == "cbramod":
        return "- CBraMod takes arbitrary channel sets: each patient's bipolar pairs that exist in all of that patient's files are fed as channels (200 Hz, 0.3 to 35 Hz band-pass). It was pretrained on TUEG, not on CHB-MIT or Sleep-EDF. chb12 is excluded because no electrode pair is present in every file."
    if enc == "cbramod-lejepa":
        return "- CBraMod-LeJEPA (`v2.2`) was adapted unlabeled (no seizure or Sleep-EDF labels; 10% subject-disjoint hold-out) using disjoint-channel prediction + SIGReg spectral whitening on batch-standardized `h` with a 200-step frozen-encoder warmup and 0.1 frozen-base tether. Because unlabeled CinC 2018 sleep PSGs were in the SSL mix, Sleep-EDF is an in-domain sleep evaluation; it did not beat pretrained CBraMod on seizure cohorts (0/3 passed), so only `sleep-edf-staging/` is shipped here."
    return "- Embeddings are the encoder's own output on the bipolar PhysioNet montages as extracted by the code repository."


def _mb(n: int) -> str:
    return f"{n / 1e6:.2f} MB"


UPSTREAM = {
    "cbramod": "Upstream notice: these weights are derived from `braindecode/cbramod-pretrained` (BSD 3-Clause, pinned revision 20102c9bf86fe1112e9d0542b33315bd0c5bbc94), the Braindecode port of CBraMod (Wang et al., arXiv:2412.07236, https://github.com/wjq-learning/CBraMod), pretrained on the Temple University Hospital EEG Corpus (TUEG). The upstream licence and copyright notice apply to the pretrained weights and are retained here by reference to that repository. Because TUEG includes the TUSZ and TUAR sub-corpora, evaluations on those are not held out from the upstream weights. ",
}
UPSTREAM["cbramod-lejepa"] = UPSTREAM["cbramod"]


def _link(base: str) -> str:
    """Markdown link(s) to the upstream Hub model(s) named in a base_model string."""
    head, sep, tail = base.partition(" + ")
    return f"[`{head}`](https://huggingface.co/{head})" + (f" + {tail}" if sep else "")


def license_text(enc: str) -> str:
    e = ENC[enc]
    if e["license"] == "cc-by-nc-4.0":
        head = "These model bundles are licensed under the Creative Commons Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0): https://creativecommons.org/licenses/by-nc/4.0/legalcode\n\nThey are derived from embeddings of `facebook/universal-brain-base`, which is itself released under CC BY-NC 4.0. Research and non-commercial use only."
    else:
        head = "These model bundles are licensed under the BSD 3-Clause licence, matching the encoder they are derived from (`" + e["base_model"] + "`).\n\nCopyright (c) 2026 Listening Post. "+UPSTREAM.get(enc,"")+"Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met: (1) redistributions retain the above copyright notice, this list of conditions and the following disclaimer; (2) redistributions in binary form reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution; (3) neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.\n\nTHIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS \"AS IS\" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE."
    data_note = (
        "The encoder was adapted unlabeled on OpenNeuro ds004504 (CC0 1.0), OpenNeuro ds003775 (CC0 1.0), and PhysioNet/CinC 2018 (ODC-By v1.0), and the sleep-staging reference bundle was fitted on Sleep-EDF Expanded (PhysioNet). No recordings are included here.\n"
        if enc == "cbramod-lejepa"
        else "The data the bundles were fitted on (CHB-MIT and Sleep-EDF Expanded) is distributed by PhysioNet under its own terms; no recordings are included here.\n"
    )
    return (
        f"{head}\n\nThe SteadyState code that reads and writes these bundles is Apache-2.0 licensed: https://github.com/ListeningPost/steadystate\n\n"
        + data_note
    )


def _headline(e: dict, chb: dict | None, sleep: dict | None) -> str:
    """One bold metric line in the style of the other Listening Post cards (numbers in backticks, from the same tables below)."""
    rows = {r[0]: r for r in e["chb"]["rows"]}
    m0, m3 = rows["M0 global head"], rows["M3 certified (primary gate)"]
    k = e["cohort"]
    sizes = " / ".join(_mb(b["bytes"]) for b in (chb, sleep) if b)
    return (f"**`{e['dim']}`-d frozen encoder embeddings (`{e['base_model']}`) · CHB-MIT leave-one-subject-out ({k['chb_patients']} patients, `{k['events']}` seizures): "
            f"event sensitivity `{m0[1]}` → `{m3[1]}` (M0 → certified M3) at `{m0[2]}` → `{m3[2]}` false alarms/h · Sleep-EDF default calibration: gate passes `{e['sleep']['rows'][0][1]}` of subjects · "
            f"CPU fit in seconds · Bundles: `{sizes}` per task.**")


def model_card(enc: str, built: list[dict]) -> str:
    e = ENC[enc]
    k = e["cohort"]
    by_task = {b["task"]: b for b in built}
    chb, sleep = by_task.get("chb-mit-seizure"), by_task.get("sleep-edf-staging")
    lines = [
        "---",
        f"license: {e['license']}",
        "library_name: steadystate",
        f"base_model: {e['base_model']}",
        "tags:",
        *[f"- {t}" for t in ("eeg", "brain-foundation-model", "seizure-detection", "sleep-staging", "conformal-prediction", "calibration", "safetensors")],
        "datasets:",
        "- chb-mit",
        "- sleep-edf",
        "---",
        "",
        f"# SteadyState reference bundles for {e['title']} (Listening Post)",
        "",
        DISCLAIMER,
        "",
        _headline(e, chb, sleep),
        "",
        "SteadyState adapts a **frozen** EEG foundation encoder to one new subject on a CPU, in seconds, and refuses to use the adaptation if it makes any class worse. A rare class (a seizure, a sleep stage) is the first thing a naive per-subject probe loses; here the correction is fitted, judged class by class on a later slice of the subject's own data, and only then allowed to replace the population head. Online conformal control then watches the stream for drift.",
        "",
        f"This repository holds the **reference bundles** for `{e['base_model']}`: everything the method needs from the reference cohort, so a new subject can be adapted with no outside state. Code: https://github.com/ListeningPost/steadystate (Apache-2.0).",
        "",
        "### Listening Post SteadyState Hugging Face Repositories",
        *[f"- **{ENC[k]['title']}** (`{ENC[k]['license']}`): [`{ENC[k]['repo']}`](https://huggingface.co/{ENC[k]['repo']})" for k in ENC],
        "- **Interactive Space (replay on recorded streams):** [`sethington/steadystate`](https://huggingface.co/spaces/sethington/steadystate)",
        "- **Code (Apache-2.0):** [`ListeningPost/steadystate`](https://github.com/ListeningPost/steadystate)",
        "",
        "## Quickstart",
        "",
        "```python",
        "# pip install listeningpost-steadystate",
        "from steadystate import SteadyStateHead",
        f"head = SteadyStateHead.from_pretrained(\"{e['repo']}\", subfolder=\"chb-mit-seizure\")",
        f"p0 = head.predict_proba(h)                      # h: [N, {e['dim']}] pooled final-layer embeddings of the frozen encoder",
        "patch, cert = head.adapt(h_fit, y_fit, h_cert, y_cert, out_path=\"patch.safetensors\")  # fit earlier windows, certify on later ones",
        "guard = head.make_conformal(mondrian=True)       # online class-conditional conformal control, warm-started from the bundle",
        "```",
        "",
        "`h` is the encoder's pooled final-layer embedding as written by `scripts/01_extract_embeddings.py` in the code repository. The written `patch.safetensors` loads with `steadystate.read_patch()`, which refuses a patch that did not pass its gate. The check is metadata-verified and provenance-pinned (certification flag, encoder id, schema, shapes, SHA-256 content digest): a safety contract, not cryptographic tamper resistance; the file is not signed.",
        "",
        "## What is in the repository",
        "",
        "| Folder | Task | Classes | Reference cohort | Size |",
        "|---|---|---|---|---|",
    ]
    if chb:
        lines.append(f"| `chb-mit-seizure/` | seizure detection | `non_seizure`, `seizure` (critical) | {chb['subjects']} patients, {chb['windows']:,} 8 s windows | {_mb(chb['bytes'])} |")
    if sleep:
        lines.append(f"| `sleep-edf-staging/` | sleep staging | `Wake`, `N1` (critical), `N2`, `N3`, `REM` | {sleep['subjects']} subjects, {sleep['windows']:,} 30 s windows | {_mb(sleep['bytes'])} |")
    lines += [
        "",
        "Each folder holds `config.json` and `model.safetensors`:",
        "",
        "- `m0_weight` `[C, D]`, `m0_bias` `[C]`: the population head (M0), fitted on every reference subject.",
        "- `ref_mean` `[D]`, `ref_std` `[D]`: the standardization the encoder's output goes through first, `(h - ref_mean) / ref_std`. Raw outputs carry a few huge constant dimensions that otherwise swamp the normalization.",
        "- `c_anchor` `[D, D]`: the shrunk second-moment matrix of the reference cohort that the anchored patch is pulled toward.",
        "- `mondrian_warm_scores_<class>` `[250]`: a quantile summary of **out-of-fold** non-conformity scores per class (subjects in five groups, each scored by a head fitted on the other four), which seeds the class-conditional controller so a rare class with a handful of calibration windows is not abstained on by default.",
        "",
        "Loading fails closed: a missing tensor, a wrong shape, a non-finite value or an unknown schema raises `Refused`.",
        "",
        "## What the bundle is, and is not",
        "",
        "- **The population head is fitted on the whole reference cohort, including every patient and subject named below.** Use it on NEW subjects or a different dataset. Scoring it on CHB-MIT or Sleep-EDF subjects is in-sample and will look better than it is. The numbers below were measured leave-one-subject-out, with the head refitted without the subject being tested, not on these files.",
        "- It is a reference for adaptation, not a stand-alone classifier. The method's value is the per-subject patch and the gate that decides whether to use it.",
        "- It expects embeddings from exactly this encoder, with the same pooling and windowing, at the same sampling rate. The config pins the encoder id and a digest of its weights.",
        "- Some subjects never pass the gate. That is intended: they keep the population head.",
        "",
        "## Pilot results (method, leave-one-subject-out)",
        "",
        f"Frozen `{e['base_model']}` embeddings, two public datasets, {k['chb_patients'] + k['sleep_subjects']} subjects in all. Intervals are paired bootstrap 95% over subjects. The full write-up, including what did not work, is in the code repository `README.md`.",
        "",
        f"### CHB-MIT seizure detection ({k['chb_patients']} patients with four or more seizures, {k['events']} events, {k['hours']} h)",
        "",
        "| method | event sensitivity | false alarms / hour |",
        "|---|---|---|",
        *[f"| {a} | {b} | {c} |" for a, b, c in e["chb"]["rows"]],
        "",
        "| paired delta | event sensitivity | false alarms / hour | macro-F1 |",
        "|---|---|---|---|",
        *[f"| {a} | {b} | {c} | {d} |" for a, b, c, d in e["chb"]["deltas"]],
        "",
        e["chb"]["gate"] + " " + e["chb"]["conformal"],
        "",
        "The certified patch recovers seizures the population head misses, **at a cost in false alarms**. The naive probe (M1) is the failure the gate exists to prevent.",
        "",
        f"### Sleep-EDF staging ({k['sleep_subjects']} subjects, night 1 to night 2, critical class N1)",
        "",
        "| calibration on night 1 | primary gate pass | M3 - M0 macro-F1 | M1 - M0 macro-F1 | M3 - M0 N1 recall |",
        "|---|---|---|---|---|",
        *[f"| {a} | {b} | {c} | {d} | {f} |" for a, b, c, d, f in e["sleep"]["rows"]],
        "",
        "On Sleep-EDF the gate mostly refuses: most subjects keep the population head. With 30 or 5 minutes of calibration the naive probe loses about 0.45 to 0.5 macro-F1 and the gate keeps the population head for nearly everyone. The patch does not help where there is too little calibration data to certify it.",
        "",
        "![SteadyState pilot summary](figures/pilot_summary.png)",
        "",
        "## Caveats",
        "",
        "- Retrospective, public datasets only. Nothing here has been tested on patients or cleared for clinical use.",
        "- Forward-in-time splits with a 60 s guard; hyperparameters are chosen on a `select` slice that is not the `certify` slice. CHB-MIT patients with fewer than four seizures are skipped.",
        f"- {k['low_support']} of {k['chb_patients']} CHB-MIT patients have fewer than 20 seizure windows in the certify slice, so per-class conformal results are noisy.",
        "- A causal 64 s sequence head did not reach the pre-registered 80% sensitivity at 0.25 false alarms per hour, so no sequence model is released.",
        _enc_caveat(enc),
        "",
        "## Licence",
        "",
        e["license_note"],
        "",
        PHYSIONET,
        "",
        CITATION,
        "",
    ]
    return "\n".join(lines)


def _split_summary(enc: str, built_by_enc: dict) -> list[str]:
    e = ENC[enc]
    sizes = " / ".join(_mb(b["bytes"]) for b in built_by_enc[enc])
    if enc == "cbramod-lejepa":
        return [f"**Sleep-staging release of a LeJEPA-adapted `braindecode/cbramod-pretrained` encoder (`encoder.safetensors`) plus a Sleep-EDF reference bundle · CPU fit in seconds · files `{sizes}`.**", ""]
    return [f"**Frozen `{e['base_model']}` encoder (`{e['dim']}`-d embeddings) · two public PhysioNet tasks (CHB-MIT seizure detection, Sleep-EDF staging) · CPU fit in seconds · Bundles: `{sizes}`.**", ""]


def _siblings_md(enc: str) -> list[str]:
    return [
        "### Listening Post SteadyState on the Hub", "",
        *[f"- **{ENC[k]['title']}** (`{ENC[k]['license']}`): [`{ENC[k]['repo']}`](https://huggingface.co/{ENC[k]['repo']})" + (" (this repository)" if k == enc else "") for k in ORDER],
        "- **Collection:** [SteadyState](https://huggingface.co/collections/listeningpost/steadystate-6b21790fd4a8efac09ec80f8)",
        "- **Interactive Space (replay on recorded streams):** [`sethington/steadystate`](https://huggingface.co/spaces/sethington/steadystate)",
        "- **Code (Apache-2.0):** [`ListeningPost/steadystate`](https://github.com/ListeningPost/steadystate)", "",
    ]


def _split_intro(enc: str) -> list[str]:
    e = ENC[enc]
    what = "the BSD-3 LeJEPA-adapted encoder weights and a sleep-staging reference bundle" if enc == "cbramod-lejepa" else f"the **reference bundles** for `{e['base_model']}`"
    return [
        f"This repository holds {what}: everything the method needs from the reference cohort, so a new subject can be adapted with no outside state. Code: https://github.com/ListeningPost/steadystate (Apache-2.0).", "",
        *_siblings_md(enc),
        f"**Licence: `{e['license']}`**, matching the upstream encoder" + (" (non-commercial use only)." if e["license"] == "cc-by-nc-4.0" else "."), "",
    ]


def index_card() -> str:
    """Short card for the original combined repo, kept for compatibility with listeningpost-steadystate 0.1.0."""
    return "\n".join([
        "---", "license: other", "license_name: per-folder", "license_link: LICENSE.md", "library_name: steadystate", "tags:",
        *[f"- {t}" for t in ("eeg", "brain-foundation-model", "seizure-detection", "sleep-staging", "conformal-prediction", "calibration", "safetensors")],
        "---", "",
        "# SteadyState reference bundles: index (Listening Post)", "", DISCLAIMER, "",
        "**This repository is the v0.1 layout, kept so `listeningpost-steadystate==0.1.0` keeps working. The bundles now live in one repository per encoder, grouped in the SteadyState collection. Use the repositories below for new work.**", "",
        *_siblings_md(""),
        "## Licences: they differ by folder", "",
        "The folders in this repository are the same files as in the per-encoder repositories.", "",
        "| Folder | Encoder | Licence | Use |", "|---|---|---|---|",
        *[f"| `{ENC[k]['dir']}/` | {_link(ENC[k]['base_model'])} | `{ENC[k]['license']}` | {'Commercial use permitted' if ENC[k]['license'] == 'bsd-3-clause' else '**Research and non-commercial use only**'} |" for k in ORDER], "",
        "**`universal-brain/` is CC BY-NC 4.0 (non-commercial); the other folders are BSD-3-Clause.** Each folder carries its own `LICENSE`; `LICENSE.md` repeats this table.", "",
        PHYSIONET, "", CITATION, "",
    ])


REPO = "listeningpost/steadystate-eeg"
ORDER = ("cbramod", "cbramod-lejepa", "labram", "universal-brain")  # commercially permissive first


def _physionet_for(enc: str | None) -> str:
    """The attribution block; in a per-encoder repo, only the datasets that repo's files depend on."""
    if enc is None:
        return PHYSIONET
    lines = PHYSIONET.split("\n")
    ssl = [l for l in lines if "SSL" in l and l.startswith("- ")]
    if enc == "cbramod-lejepa":
        return "\n".join(l.replace("`cbramod-lejepa/` SSL", "this repository's SSL").replace("used in `cbramod-lejepa/` SSL", "used in this repository's SSL") for l in lines)
    return "\n".join(l for l in lines if l not in ssl)


def repo_license_md() -> str:
    rows = "\n".join(f"| `{ENC[k]['dir']}/` | {_link(ENC[k]['base_model'])} | `{ENC[k]['license']}` | {'Commercial use permitted' if ENC[k]['license'] == 'bsd-3-clause' else 'Research and non-commercial use only'} |" for k in ORDER)
    return (
        "# Licences\n\nThis repository holds bundles (and the `cbramod-lejepa/` adapted encoder checkpoint) under **two different licences**. The licence that applies is the one in the folder you use; each folder has its own `LICENSE`.\n\n"
        "| Folder | Encoder | Licence | Use |\n|---|---|---|---|\n" + rows + "\n\n"
        "The SteadyState code that reads and writes these bundles is Apache-2.0 licensed: https://github.com/ListeningPost/steadystate\n"
    )


def repo_card(built_by_enc: dict[str, list[dict]], only: str | None = None) -> str:
    """Card for the original combined repo (only=None) or for one per-encoder repo (only=<encoder>, files at the repo root)."""
    present = [only] if only else [k for k in ORDER if k in built_by_enc]
    split = only is not None
    D = (lambda k: "") if split else (lambda k: f"{ENC[k]['dir']}/")
    e0 = ENC[only] if split else None
    others = [k for k in ORDER if k != only]
    out = [
        "---", *(([f"license: {e0['license']}"]) if split else ["license: other", "license_name: per-folder", "license_link: LICENSE.md"]), "library_name: steadystate", "tags:",
        *[f"- {t}" for t in ("eeg", "brain-foundation-model", "seizure-detection", "sleep-staging", "conformal-prediction", "calibration", "jepa", "safetensors")],
        "base_model:", *([f"- {e0['base_model'].split(' + ')[0]}"] if split else ["- facebook/universal-brain-base", "- braindecode/cbramod-pretrained", "- braindecode/labram-pretrained"]),
        "datasets:", "- chb-mit", "- sleep-edf", "---", "",
        (f"# SteadyState reference bundles for {e0['title']} (Listening Post)" if split else "# SteadyState reference bundles for EEG foundation encoders (Listening Post)"), "", DISCLAIMER, "",
        *(_split_summary(only, built_by_enc) if split else [
        "**Four frozen encoders (`cbramod`, `cbramod-lejepa`, `labram`, `universal-brain`) · two public PhysioNet tasks (CHB-MIT seizure detection, Sleep-EDF staging) · CPU fit in seconds · "
        "Bundles: `0.17 MB` (CBraMod, LaBraM) and `2.4 MB` (universal-brain) per task, plus `cbramod-lejepa/encoder.safetensors` (~20 MB BSD-3 sleep encoder).**", "", ""]),
        "SteadyState adapts a **frozen** EEG foundation encoder to one new subject on a CPU, in seconds, and refuses to use the adaptation if it makes any class worse. A rare class (a seizure, a sleep stage) is the first thing a naive per-subject probe loses; here the correction is fitted, judged class by class on a later slice of the subject's own data, and only then allowed to replace the population head. Online conformal control then watches the stream for drift.", "",
        *(_split_intro(only) if split else [
        "This repository holds the **reference bundles** (and the BSD-3 `cbramod-lejepa/` sleep-adapted encoder weights): everything the method needs from the reference cohort, so a new subject can be adapted with no outside state. Code: https://github.com/ListeningPost/steadystate (Apache-2.0).", "",
        "## Licences: they differ by folder", "",
        "| Folder | Encoder | Licence | Use |", "|---|---|---|---|",
        *[f"| `{ENC[k]['dir']}/` | {_link(ENC[k]['base_model'])} | `{ENC[k]['license']}` | {'Commercial use permitted' if ENC[k]['license'] == 'bsd-3-clause' else '**Research and non-commercial use only**'} |" for k in present], "",
        "**`universal-brain/` is CC BY-NC 4.0 (non-commercial); the other folders are BSD-3-Clause.** Check the folder before you use a bundle. Each folder carries its own `LICENSE`; `LICENSE.md` at the root repeats this table.", "",
        ]),
        "## Quickstart", "", "```python", "# pip install listeningpost-steadystate", "from steadystate import SteadyStateHead",
        (f"head = SteadyStateHead.from_pretrained(\"{e0['repo']}\", subfolder=\"{'sleep-edf-staging' if only == 'cbramod-lejepa' else 'chb-mit-seizure'}\")" if split else f"head = SteadyStateHead.from_pretrained(\"{REPO}\", subfolder=\"cbramod/chb-mit-seizure\")   # or cbramod-lejepa/sleep-edf-staging, labram/..., universal-brain/..."),
        "p0 = head.predict_proba(h)                      # h: [N, D] pooled final-layer embeddings of the matching frozen encoder (D = 200, or 768 for universal-brain)",
        "patch, cert = head.adapt(h_fit, y_fit, h_cert, y_cert, out_path=\"patch.safetensors\")  # fit earlier windows, certify on later ones",
        "guard = head.make_conformal(mondrian=True)       # online class-conditional conformal control, warm-started from the bundle", "```", "",
        "`h` can be extracted with `steadystate.encoders.embed_eeg(..., encoder='cbramod' | 'cbramod-lejepa' | 'labram')` (`pip install 'listeningpost-steadystate[biosignal]'`) or `scripts/01_extract_embeddings.py`. The written `patch.safetensors` loads with `steadystate.read_patch()`, which refuses a patch that did not pass its gate. The check is metadata-verified and provenance-pinned (certification flag, encoder id, schema, shapes, SHA-256 content digest): a safety contract, not cryptographic tamper resistance; the file is not signed.", "",
        "## What is in the repository", "", "| Folder | Task / contents | Classes | Reference cohort | Size |", "|---|---|---|---|---|",
    ]
    for k in present:
        by = {b["task"]: b for b in built_by_enc[k]}
        if "encoder" in by:
            b = by["encoder"]; out.append(f"| `{D(k)}encoder.safetensors` | LeJEPA-adapted CBraMod encoder weights (BSD-3, sha256 `{b['sha256'][:12]}...`) | — | 447 unlabeled EEG subjects (`OpenNeuro CC0` + `CinC 2018`) | {_mb(b['bytes'])} |")
        if "chb-mit-seizure" in by:
            b = by["chb-mit-seizure"]; out.append(f"| `{D(k)}chb-mit-seizure/` | seizure detection | `non_seizure`, `seizure` (critical) | {b['subjects']} patients, {b['windows']:,} 8 s windows | {_mb(b['bytes'])} |")
        if "sleep-edf-staging" in by:
            b = by["sleep-edf-staging"]; out.append(f"| `{D(k)}sleep-edf-staging/` | sleep staging | `Wake`, `N1` (critical), `N2`, `N3`, `REM` | {b['subjects']} subjects, {b['windows']:,} 30 s windows | {_mb(b['bytes'])} |")
    out += ["", "Each task folder holds `config.json` and `model.safetensors`:", ""]
    out += [
        "- `m0_weight` `[C, D]`, `m0_bias` `[C]`: the population head (M0), fitted on every reference subject.",
        "- `ref_mean` `[D]`, `ref_std` `[D]`: the standardization the encoder's output goes through first, `(h - ref_mean) / ref_std`. Raw outputs carry a few huge constant dimensions that otherwise swamp the normalization.",
        "- `c_anchor` `[D, D]`: the shrunk second-moment matrix of the reference cohort that the anchored patch is pulled toward.",
        "- `mondrian_warm_scores_<class>` `[250]`: a quantile summary of **out-of-fold** non-conformity scores per class (subjects in five groups, each scored by a head fitted on the other four), which seeds the class-conditional controller so a rare class with a handful of calibration windows is not abstained on by default.",
        "", "Loading fails closed: a missing tensor, a wrong shape, a non-finite value or an unknown schema raises `Refused`.", "",
        "## What a bundle is, and is not", "",
        "- **The population head is fitted on the whole reference cohort, including every patient and subject named below.** Use it on NEW subjects or a different dataset. Scoring it on CHB-MIT or Sleep-EDF subjects is in-sample and will look better than it is. The numbers below were measured leave-one-subject-out, with the head refitted without the subject being tested, not on these files.",
        "- It is a reference for adaptation, not a stand-alone classifier. The method's value is the per-subject patch and the gate that decides whether to use it.",
        "- It expects embeddings from exactly the encoder named in its folder, with the same pooling and windowing, at the same sampling rate. The config pins the encoder id and a digest of its weights.",
        "- Some subjects never pass the gate. That is intended: they keep the population head.", "",
        "## Pilot results (method, leave-one-subject-out)", "",
        "Intervals are paired bootstrap 95% over subjects. The full write-up, including what did not work, is in the code repository `README.md`.", "",
    ]
    for kk in present:
        e = ENC[kk]; k = e["cohort"]
        if kk == "cbramod-lejepa":
            out += [
                f"## {e['title']} (" + ("" if split else f"`{e['dir']}/`, ") + f"`{e['license']}`)", "",
                "Sleep-only BSD-3 release: `braindecode/cbramod-pretrained` adapted unlabeled via Good-View disjoint-channel LeJEPA + SIGReg spectral whitening on 447 subjects (`OpenNeuro ds004504` + `ds003775`, 198 subjects CC0; `PhysioNet CinC 2018`, 249 subjects ODC-By v1.0; zero Sleep-EDF or seizure labels). Un-collapses `CBraMod`'s final layer (`h_last > layer 1`).", "",
                f"### Sleep-EDF staging vs. pretrained CBraMod ({k['sleep_subjects']} subjects, night 1 to night 2, critical class N1)", "",
                "| head | pretrained CBraMod macro-F1 | CBraMod-LeJEPA macro-F1 | paired diff [95% CI] |", "|---|---|---|---|",
                *[f"| {a} | {b} | {c} | {d} |" for a, b, c, d in e["sleep"]["vs_pretrained"]], "",
                "| stage | M0 recall diff [95% CI] | M3 recall diff [95% CI] | M0 F1 diff [95% CI] | M3 F1 diff [95% CI] |", "|---|---|---|---|---|",
                *[f"| {a} | {b} | {c} | {d} | {f} |" for a, b, c, d, f in e["sleep"]["per_stage"]], "",
                "Every stage point difference is non-negative with zero stage regressions (`W`, `N1`, `N3` recall/F1 significant at M0). Short-calibration M3 loss at 5 and 30 min is unchanged (`v2 - pretrained` M3 is `+0.034 [+0.023, +0.045]` at 5 min and `+0.039 [+0.019, +0.060]` at 30 min).", "",
                f"Encoder note: {_enc_caveat(kk)[2:]}", "",
            ]
            continue
        out += [
            f"## {e['title']} (" + ("" if split else f"`{e['dir']}/`, ") + f"`{e['license']}`)", "",
            f"Frozen `{e['base_model']}` embeddings, two public datasets, {k['chb_patients'] + k['sleep_subjects']} subjects in all.", "",
            f"### CHB-MIT seizure detection ({k['chb_patients']} patients with four or more seizures, {k['events']} events, {k['hours']} h)", "",
            "| method | event sensitivity | false alarms / hour |", "|---|---|---|", *[f"| {a} | {b} | {c} |" for a, b, c in e["chb"]["rows"]], "",
            "| paired delta | event sensitivity | false alarms / hour | macro-F1 |", "|---|---|---|---|", *[f"| {a} | {b} | {c} | {d} |" for a, b, c, d in e["chb"]["deltas"]], "",
            e["chb"]["gate"] + " " + e["chb"]["conformal"], "",
            f"### Sleep-EDF staging ({k['sleep_subjects']} subjects, night 1 to night 2, critical class N1)", "",
            "| calibration on night 1 | primary gate pass | M3 - M0 macro-F1 | M1 - M0 macro-F1 | M3 - M0 N1 recall |", "|---|---|---|---|---|",
            *[f"| {a} | {b} | {c} | {d} | {f} |" for a, b, c, d, f in e["sleep"]["rows"]], "",
            f"Encoder note: {_enc_caveat(kk)[2:]}", "",
        ]
    out += [
        *([] if only == "cbramod-lejepa" else [
        "The certified patch recovers seizures the population head misses, **at a cost in false alarms**. The naive probe (M1) is the failure the gate exists to prevent. On Sleep-EDF the gate mostly refuses: most subjects keep the population head, and with 30 or 5 minutes of calibration the naive probe loses about 0.45 to 0.5 macro-F1. The patch does not help where there is too little calibration data to certify it.", "",
        "![SteadyState pilot summary](figures/pilot_summary.png)", "",
        ]),
        "## Caveats", "",
        "- Retrospective, public datasets only. Nothing here has been tested on patients or cleared for clinical use.",
        "- Forward-in-time splits with a 60 s guard; hyperparameters are chosen on a `select` slice that is not the `certify` slice. CHB-MIT patients with fewer than four seizures are skipped.",
        *([] if only == "cbramod-lejepa" else [
        "- Most CHB-MIT patients have fewer than 20 seizure windows in the certify slice (17 of 18 for universal-brain and LaBraM, 16 of 17 for CBraMod), so per-class conformal results are noisy.",
        ]),
        "- A causal 64 s sequence head did not reach the pre-registered 80% sensitivity at 0.25 false alarms per hour, so no sequence model is released.",
        *(["- `cbramod-lejepa/` is shipped for **sleep staging only**: its SSL corpus included unlabeled CinC 2018 sleep PSG recordings (in-domain for Sleep-EDF), and it did not clear the seizure promotion bar (`0/3` seizure cohorts passed)."] if only in (None, "cbramod-lejepa") else []),
        "",
        "## Licence", "",
        *([f"This repository is licensed under `{e0['license']}`: " + e0["license_note"], ""] if split else [
        "See the table at the top: **per folder**. `cbramod/`, `cbramod-lejepa/`, and `labram/` are BSD-3-Clause; `universal-brain/` is CC BY-NC 4.0 (matching `facebook/universal-brain-base`). The SteadyState code is Apache-2.0.", "",
        ]),
        _physionet_for(only), "", CITATION, "",
    ]
    text = "\n".join(out)
    return text.replace("`cbramod-lejepa/` is shipped", "This repository is shipped") if split else text
