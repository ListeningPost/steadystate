#!/usr/bin/env python3
"""Build the data files of the Space (three tabs). Only derived probabilities, labels, decisions and metadata go in; no EEG, ECG or PSG samples, no recording names, no clock time.

Tab 1, CHB-MIT streams -> trace.npz. Per encoder (universal-brain, cbramod, labram) and case: the per-window seizure probability of M0 (population head), M1 (naive per-patient probe) and M3 (gated patch, or M0 when the gate refused), the window label,
the gaps between window timestamps (uint32 seconds; timestamps are shifted to start at 0), the certify slice (labels and M3 probabilities, for the online conformal controller), the gate verdict and the window length. Probabilities are float16.
  The dumps come from scripts/09d_regen_chb_cases.py (scripts/02_run_benchmark.py does not dump M1); that script reproduces 02's saved probabilities, see its docstring.
Tab 2, CinC 2015 -> icu.npz, from scripts/09f_regen_icu_space.py (out-of-fold probabilities, thresholds, Mondrian and entropy-rule suppression decisions per representation, head and alpha) plus facts read from the Track A outputs.
Tab 3, CinC 2018 -> cinc.npz, from scripts/10b_cinc2018_space_pack.py (about 200 held-out epochs with their top-5 HypothesisBridge candidates, abstain flags for every alpha, the full-set numbers).
It also copies conformal.py, events.py and bridge.py from src/steadystate/ byte for byte into <space-dir>/steadystate_core/ (plus a two-line stand-in for math_core.Refused), because the Space must not pull the full package: the name `steadystate` on PyPI is a different project.

Usage: python scripts/09_build_space_trace.py --probs universal-brain=<dir> cbramod=<dir> labram=<dir> --out dist/hf/steadystate-space/trace.npz [--icu-pack P --icu-dir ~/steadystate-data/icu2015] [--cinc-pack P]"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np

CASES = ("chb14", "chb04", "chb06", "chb20", "chb10")
SRC = Path(__file__).resolve().parents[1] / "src" / "steadystate"


def pack_chb(specs: list[str]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for spec in specs:
        enc, _, folder = spec.partition("=")
        for sid in CASES:
            d = np.load(Path(folder) / f"{sid}.npz", allow_pickle=True)
            ts = d["ts_tst"].astype(np.float64)
            k = f"{enc}_{sid}"
            out[f"{k}_dts"] = np.diff(ts, prepend=ts[0]).round().astype(np.uint32)  # seconds between consecutive windows, first = 0
            out[f"{k}_y"] = d["y_tst"].astype(np.uint8)
            out[f"{k}_p0"] = d["p0_tst"][:, 1].astype(np.float16)
            out[f"{k}_p1"] = d["p1_tst"][:, 1].astype(np.float16)
            out[f"{k}_p3"] = d["p3_tst"][:, 1].astype(np.float16)
            out[f"{k}_y_cert"] = d["y_cer"].astype(np.uint8)
            out[f"{k}_p3_cert"] = d["p3_cer"][:, 1].astype(np.float16)
            out[f"{k}_gate"] = np.array(int(d["gate_passed"]), dtype=np.uint8)
            out[f"{k}_window_sec"] = np.array(float(d["window_sec"]), dtype=np.float32)
    return out


def parse_tables(tables_md: Path) -> dict:
    """Rows of Table 1 (scores with CIs) and of Table 4 (paired differences) as the Track A report printed them, so the Space can quote them next to its own recomputation."""
    t1, t4 = [], []
    for line in tables_md.read_text().splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if re.match(r"^h_\w+$", c[0]) and len(c) == 8 and c[1] in ("M0", "M1", "M3"):
            t1.append({"fs": c[0], "method": c[1], "score_ci": c[2], "tpr": c[3], "tnr": c[4], "fn": c[5], "fp": c[6], "auroc_ci": c[7]})
        if re.match(r"^h_\w+$", c[0]) and len(c) == 6 and c[1] in ("M3 - M0", "M3 - M1", "M1 - M0"):
            t4.append({"fs": c[0], "cmp": c[1], "diff_ci": c[2], "ci_lower_gt0": c[3], "fn_by_type": c[4], "any_type_more_fn": c[5]})
    assert len(t1) == 9 and len(t4) == 9, (len(t1), len(t4))
    return {"table1": t1, "table4": t4}


def pack_icu(pack: Path, icu_dir: Path) -> dict[str, np.ndarray]:
    d = np.load(pack)
    out = {k: d[k] for k in d.files}
    y, typ = d["y"].astype(bool), d["typ"]
    res = icu_dir / "results"
    facts = parse_tables(res / "tables.md")
    gate = json.loads((res / "gate_log.json").read_text())
    facts["gate_pass"] = {fs: int(sum(bool(v["passed"]) for fold in gate[fs] for v in fold.values())) for fs in gate}
    facts["gate_total"] = {fs: int(sum(len(fold) for fold in gate[fs])) for fs in gate}
    facts["verdict"] = json.loads((res / "verdict.json").read_text())
    ws = np.load(res / "warmstart_masks.npz")
    asy = typ == 0
    own = np.unpackbits(d["sup_h_moment_M3_5_mondrian"])[: len(y)].astype(bool)
    assert (own == ws["M3_pooled"]).all(), "re-run M4 decisions differ from the stored pooled decisions of the warm-start follow-up"
    facts["warmstart"] = {"identical_decisions": {b: bool((ws[f"{b}_pooled"] == ws[f"{b}_warm"]).all()) for b in ("M3", "M1", "M0")},
                          "asystole_true": int((y & asy).sum()), "asystole_missed_pooled": int((ws["M3_pooled"] & y & asy).sum()), "asystole_missed_warm": int((ws["M3_warm"] & y & asy).sum()),
                          "asystole_missed_cold": int((ws["M3_cold"] & y & asy).sum()), "cold_false_alarms_suppressed": int((ws["M3_cold"] & ~y).sum()), "pooled_false_alarms_suppressed": int((ws["M3_pooled"] & ~y).sum()), "n_false": int((~y).sum())}
    out["facts"] = np.array(json.dumps(facts))
    return out


def vendor(space_dir: Path) -> None:
    dst = space_dir / "steadystate_core"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("conformal.py", "events.py", "bridge.py"):
        shutil.copyfile(SRC / name, dst / name)
    (dst / "__init__.py").write_text('"""Byte-for-byte copies of steadystate/conformal.py, events.py and bridge.py (Apache-2.0, https://github.com/ListeningPost/steadystate), so the Space needs numpy only."""\n')
    (dst / "math_core.py").write_text('"""Stand-in for steadystate.math_core.Refused (the full module imports torch; the Space does not need it)."""\n\n\nclass Refused(ValueError):\n    """Raised when a patch fails certification gates or provenance checks."""\n')
    for name in ("conformal.py", "events.py", "bridge.py"):
        assert hashlib.sha256((SRC / name).read_bytes()).digest() == hashlib.sha256((dst / name).read_bytes()).digest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True, help="encoder=dir of per-case probability dumps (from 09d_regen_chb_cases.py)")
    ap.add_argument("--out", type=Path, required=True, help="trace.npz; icu.npz and cinc.npz are written beside it")
    ap.add_argument("--icu-pack", type=Path)
    ap.add_argument("--icu-dir", type=Path)
    ap.add_argument("--cinc-pack", type=Path)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **pack_chb(a.probs))
    print(f"wrote {a.out} ({a.out.stat().st_size / 1024:.0f} KB)")
    if a.icu_pack:
        np.savez_compressed(a.out.parent / "icu.npz", **pack_icu(a.icu_pack, a.icu_dir))
        print(f"wrote icu.npz ({(a.out.parent / 'icu.npz').stat().st_size / 1024:.0f} KB)")
    if a.cinc_pack:
        d = np.load(a.cinc_pack)
        np.savez_compressed(a.out.parent / "cinc.npz", **{k: d[k] for k in d.files})
        print(f"wrote cinc.npz ({(a.out.parent / 'cinc.npz').stat().st_size / 1024:.0f} KB)")
    vendor(a.out.parent)
    print("vendored steadystate_core (hash-checked against src/steadystate)")


if __name__ == "__main__":
    main()
