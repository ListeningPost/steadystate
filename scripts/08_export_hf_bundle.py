#!/usr/bin/env python3
"""Export the reference bundles and Hugging Face model cards, staged under dist/hf/ (nothing is uploaded).

Reads the cached frozen-encoder embeddings (CPU only, no GPU) and writes, per encoder:

  dist/hf/steadystate-eeg/<encoder>/ (one repo, one folder per encoder)
    chb-mit-seizure/    config.json, model.safetensors
    sleep-edf-staging/  config.json, model.safetensors
    figures/pilot_summary.png
    LICENSE
    README.md           the model card (hf_model_cards.py)

A bundle is the population head, the standardization statistics, the reference covariance and out-of-fold conformal score summaries of the whole reference cohort. It holds no recordings.
The conformal warm-start scores are strictly out of fold (subjects in 5 groups, each scored by a head fitted on the others), as scripts/04_warmstart_mondrian.py requires.

  python scripts/08_export_hf_bundle.py --data-dir ~/steadystate-data --out-dir dist/hf
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from steadystate import CertificationPolicy, SteadyStateHead  # noqa: E402

from hf_model_cards import license_text, repo_card, repo_license_md, ENC as CARD_ENC  # noqa: E402

MAX_BUNDLE_BYTES = 5 * 1024 * 1024
ENCODERS = {
    "universal-brain": {"repo": "universal-brain", "license": "cc-by-nc-4.0"},  # one repo, listeningpost/steadystate-eeg, one folder per encoder (licences differ per folder)
    "labram": {"repo": "labram", "license": "bsd-3-clause"},
    "cbramod": {"repo": "cbramod", "license": "bsd-3-clause"},
}
# task folder -> (dataset, where its shards are cached under --data-dir, class_alpha of the critical class)
TASKS = {
    "chb-mit-seizure": ("chb-mit", "combined/{enc}/chb-mit", {"1": 0.15}),  # 0.15: the seizure-class level the cohort-warm-started Mondrian result in RESULTS was measured at
    "sleep-edf-staging": ("sleep-edf", "embeddings/{enc}/sleep-edf", {}),  # warm start was not measured on Sleep-EDF: no per-class level is set
}
POLICY = dict(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, min_support_to_gate=3)  # what scripts/02_run_benchmark.py gates with


def load_cohort(folder: Path):
    manifest = json.loads((folder / "cohort_manifest.json").read_text())
    hs, ys, ids = [], [], []
    shards = sorted(folder.glob("*.npz"))
    if not shards:
        raise SystemExit(f"no .npz shards in {folder}")
    for f in shards:
        d = np.load(f, allow_pickle=False)
        hs.append(d["h_last"].astype(np.float32))
        ys.append(d["y"].astype(np.int64))
        ids += [str(d["subject_id"])] * len(d["y"])
    return np.concatenate(hs), np.concatenate(ys), np.array(ids), manifest


def build(data_dir: Path, enc: str, task: str, out: Path) -> dict:
    dataset, where, class_alpha = TASKS[task]
    t0 = time.time()
    src = data_dir / where.format(enc=enc)
    if not src.exists():  # cbramod's CHB-MIT shards were extracted straight into embeddings/<enc>/<dataset>; there is no "combined" merge of several extraction runs
        src = data_dir / "embeddings" / enc / dataset
    h, y, ids, manifest = load_cohort(src)
    crit = tuple(int(c) for c in manifest.get("critical_classes", []))
    print(f"[{enc}/{task}] {len(y)} windows, {len(set(ids))} subjects, D={h.shape[1]}", flush=True)
    head = SteadyStateHead.fit_reference(
        h, y, ids,
        option_keys=manifest["option_keys"], encoder_id=manifest["encoder_id"], encoder_sha256=manifest["encoder_sha256"], task=task,
        critical_classes=crit, policy=CertificationPolicy(critical_classes=crit, **POLICY),
        conformal={"class_alpha": class_alpha}, license=ENCODERS[enc]["license"],
    )
    folder = out / task
    head.save_pretrained(folder)
    size = sum(p.stat().st_size for p in folder.iterdir())
    # the same loader a user runs, on what was just written
    back = SteadyStateHead.from_pretrained(folder)
    p_a, p_b = head.predict_proba(h[:512]), back.predict_proba(h[:512])
    err = float(np.abs(p_a - p_b).max())
    assert err < 1e-4, f"reloaded bundle differs by {err}"
    assert size < MAX_BUNDLE_BYTES, f"{folder} is {size} bytes"
    print(f"[{enc}/{task}] done in {time.time() - t0:.0f}s: {size / 1e6:.2f} MB, reload max |dp| {err:.2e}", flush=True)
    return {"task": task, "dataset": dataset, "windows": int(len(y)), "subjects": len(set(ids)), "bytes": size, "dim": int(h.shape[1])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("~/steadystate-data").expanduser())
    ap.add_argument("--out-dir", type=Path, default=Path("dist/hf"))
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=list(ENCODERS))
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--figure", type=Path, default=Path("figures/pilot_summary.png"))
    a = ap.parse_args()
    root = a.out_dir / "steadystate-eeg"
    built_by_enc = {}
    for enc in a.encoders:
        out = root / ENCODERS[enc]["repo"]
        out.mkdir(parents=True, exist_ok=True)
        built_by_enc[enc] = [build(a.data_dir, enc, t, out) for t in a.tasks]
        (out / "LICENSE").write_text(license_text(enc))
        print(f"[{enc}] staged {out}", flush=True)
    if set(built_by_enc) == set(CARD_ENC):  # the combined card needs all three encoders
        (root / "figures").mkdir(exist_ok=True)
        if a.figure.exists():
            shutil.copy(a.figure, root / "figures" / "pilot_summary.png")
        (root / "README.md").write_text(repo_card(built_by_enc))
        (root / "LICENSE.md").write_text(repo_license_md())


if __name__ == "__main__":
    main()
