#!/usr/bin/env python3
"""Export the reference bundles and Hugging Face model cards, staged under dist/hf/ (nothing is uploaded).

Reads the cached frozen-encoder embeddings (CPU only, no GPU) and writes, per encoder:

  dist/hf/repos/steadystate-eeg-<encoder>/ (one repo per encoder); dist/hf/steadystate-eeg/ is the v0.1 combined index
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
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from steadystate import CertificationPolicy, SteadyStateHead  # noqa: E402

from hf_model_cards import license_text, repo_card, repo_license_md, index_card, ENC as CARD_ENC  # noqa: E402

MAX_BUNDLE_BYTES = 5 * 1024 * 1024
ENCODERS = {
    "universal-brain": {"repo": "universal-brain", "license": "cc-by-nc-4.0", "tasks": ("chb-mit-seizure", "sleep-edf-staging")},
    "labram": {"repo": "labram", "license": "bsd-3-clause", "tasks": ("chb-mit-seizure", "sleep-edf-staging")},
    "cbramod": {"repo": "cbramod", "license": "bsd-3-clause", "tasks": ("chb-mit-seizure", "sleep-edf-staging")},
    "cbramod-lejepa": {"repo": "cbramod-lejepa", "license": "bsd-3-clause", "tasks": ("sleep-edf-staging",)},  # sleep-only: passed 1C (+3.55 M0 / +2.69 M3), failed seizure bar
}
# task folder -> (dataset, where its shards are cached under --data-dir, class_alpha of the critical class)
TASKS = {
    "chb-mit-seizure": ("chb-mit", "combined/{enc}/chb-mit", {"1": 0.15}),  # 0.15: the seizure-class level the cohort-warm-started Mondrian result in RESULTS was measured at
    "sleep-edf-staging": ("sleep-edf", "embeddings/{enc}/sleep-edf", {}),  # warm start was not measured on Sleep-EDF: no per-class level is set
}
POLICY = dict(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, min_support_to_gate=3)  # what scripts/02_run_benchmark.py gates with


def load_cohort(folder: Path):
    manifest_p = folder / "cohort_manifest.json"
    manifest = json.loads(manifest_p.read_text()) if manifest_p.exists() else {}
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


def export_lejepa_encoder(ckpt_path: Path, out: Path) -> dict:
    """Convert flat CBraMod-LeJEPA state_dict (.pt or .safetensors) -> safe, zero-pickle encoder.safetensors."""
    import torch
    from safetensors.torch import load_file, save_file

    dst = out / "encoder.safetensors"
    if str(ckpt_path).endswith(".safetensors"):
        state = load_file(str(ckpt_path), device="cpu")
    else:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = {k: v.detach().cpu().contiguous() for k, v in raw.items()}
    save_file(state, str(dst))
    back = load_file(str(dst), device="cpu")
    assert set(back) == set(state), "safetensors key mismatch"
    max_diff = max(float((back[k].float() - state[k].float()).abs().max()) for k in state)
    assert max_diff == 0.0, f"safetensors roundtrip diff {max_diff}"
    sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    size = dst.stat().st_size
    print(f"[cbramod-lejepa/encoder] wrote {dst} ({size / 1e6:.2f} MB, sha256 {sha[:12]}..., roundtrip diff {max_diff:.1e})", flush=True)
    return {"task": "encoder", "bytes": size, "sha256": sha}


def _find_lejepa_sleep_dir(data_dir: Path, override: Path | None) -> Path:
    if override is not None:
        return override
    for cand in (
        data_dir / "embeddings" / "cbramod-lejepa" / "sleep-edf",
        data_dir / "lejepa_v2" / "embeddings" / "sleep-edf",
        data_dir / "lejepa_v2" / "sleep-edf",
        data_dir / "embeddings" / "cbramod_v2" / "sleep-edf",
    ):
        if cand.exists() and list(cand.glob("*.npz")):
            return cand
    raise SystemExit("could not locate CBraMod-LeJEPA v2 Sleep-EDF shards; pass --lejepa-sleep-dir")


def _find_lejepa_ckpt(data_dir: Path, override: Path | None) -> Path:
    if override is not None:
        return override
    for cand in (
        data_dir / "lejepa_v2" / "v22_full" / "encoder.pt",
        data_dir / "lejepa_v2" / "encoder.pt",
        data_dir / "lejepa_v2" / "encoder.safetensors",
    ):
        if cand.exists():
            return cand
    raise SystemExit("could not locate CBraMod-LeJEPA v2 checkpoint (encoder.pt); pass --lejepa-ckpt")


def build(data_dir: Path, enc: str, task: str, out: Path, *, src_override: Path | None = None, encoder_id_override: str | None = None, encoder_sha_override: str | None = None) -> dict:
    dataset, where, class_alpha = TASKS[task]
    t0 = time.time()
    if src_override is not None:
        src = src_override
    else:
        src = data_dir / where.format(enc=enc)
        if not src.exists():  # cbramod's CHB-MIT shards were extracted straight into embeddings/<enc>/<dataset>; there is no "combined" merge of several extraction runs
            src = data_dir / "embeddings" / enc / dataset
    h, y, ids, manifest = load_cohort(src)
    option_keys = manifest.get("option_keys") or (["Wake", "N1", "N2", "N3", "REM"] if task == "sleep-edf-staging" else ["non_seizure", "seizure"])
    crit = tuple(int(c) for c in manifest.get("critical_classes", [1]))
    enc_id = encoder_id_override or manifest["encoder_id"]
    enc_sha = encoder_sha_override or manifest["encoder_sha256"]
    print(f"[{enc}/{task}] {len(y)} windows, {len(set(ids))} subjects, D={h.shape[1]}", flush=True)
    head = SteadyStateHead.fit_reference(
        h, y, ids,
        option_keys=option_keys, encoder_id=enc_id, encoder_sha256=enc_sha, task=task,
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
    ap.add_argument("--lejepa-ckpt", type=Path, default=None, help="path to CBraMod-LeJEPA v2 encoder.pt (or .safetensors)")
    ap.add_argument("--lejepa-sleep-dir", type=Path, default=None, help="path to CBraMod-LeJEPA v2 Sleep-EDF .npz shards")
    ap.add_argument("--figure", type=Path, default=Path("figures/pilot_summary.png"))
    a = ap.parse_args()
    root = a.out_dir / "steadystate-eeg"
    built_by_enc = {}
    for enc in a.encoders:
        out = root / ENCODERS[enc]["repo"]
        out.mkdir(parents=True, exist_ok=True)
        enc_tasks = [t for t in a.tasks if t in ENCODERS[enc]["tasks"]]
        if enc == "cbramod-lejepa":
            enc_rec = export_lejepa_encoder(_find_lejepa_ckpt(a.data_dir, a.lejepa_ckpt), out)
            sleep_dir = _find_lejepa_sleep_dir(a.data_dir, a.lejepa_sleep_dir)
            built = [enc_rec] + [
                build(a.data_dir, enc, t, out, src_override=sleep_dir, encoder_id_override=CARD_ENC["cbramod-lejepa"]["repo"], encoder_sha_override=enc_rec["sha256"])
                for t in enc_tasks
            ]
        else:
            built = [build(a.data_dir, enc, t, out) for t in enc_tasks]
        built_by_enc[enc] = built
        (out / "LICENSE").write_text(license_text(enc))
        print(f"[{enc}] staged {out}", flush=True)
    if set(built_by_enc) == set(CARD_ENC):  # the combined card needs every configured encoder
        (root / "figures").mkdir(exist_ok=True)
        if a.figure.exists():
            shutil.copy(a.figure, root / "figures" / "pilot_summary.png")
        (root / "README.md").write_text(index_card())  # the original combined repo is now an index (kept for 0.1.0 compatibility)
        (root / "LICENSE.md").write_text(repo_license_md())
        # one repository per encoder, files at the repo root, each with its own card and licence
        split_root = a.out_dir / "repos"
        for enc in built_by_enc:
            dst = split_root / CARD_ENC[enc]["repo"].split("/")[1]
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(root / ENCODERS[enc]["repo"], dst)  # task folders, LICENSE, (lejepa) encoder.safetensors
            if a.figure.exists() and enc != "cbramod-lejepa":
                (dst / "figures").mkdir(exist_ok=True)
                shutil.copy(a.figure, dst / "figures" / "pilot_summary.png")
            (dst / "README.md").write_text(repo_card(built_by_enc, only=enc))
            print(f"[{enc}] split repo staged {dst}", flush=True)


if __name__ == "__main__":
    main()
