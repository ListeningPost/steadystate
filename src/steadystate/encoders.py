"""Thin, optional raw-waveform adapters: EDF / array in, frozen-encoder embeddings out.

This module removes the glue every new dataset needs (channel names, montage, filtering, resampling, hour-long segmenting, sensor dropout) so that a raw recording can be turned into the `h` matrices the rest of
SteadyState consumes. Everything heavy is imported lazily INSIDE functions: `import steadystate.encoders` needs only NumPy and SciPy (plus what `steadystate/__init__` itself imports), and a missing optional package raises an
ImportError that names the extra to install (`pip install listeningpost-steadystate[biosignal]` for EEG, `listeningpost-steadystate[timeseries]` for MOMENT).

  embed_eeg(raw_or_edf_path, ...)     CBraMod (default) or LaBraM on an mne Raw or an EDF path -> {"h", "h_layers", "t_start", "channels", "window_sec", "health", ...}
  embed_timeseries(x, fs, ...)        MOMENT-1-base on any [N, C, T] or [C, T] waveform (ECG, ABP, PPG, IMU, industrial sensors) -> {"h", "t_start", "window_sec", "health", ...}

Pinned revisions (the ones every cached shard in this project was produced with): CBraMod `braindecode/cbramod-pretrained` @ 20102c9bf86fe1112e9d0542b33315bd0c5bbc94; MOMENT `AutonLab/MOMENT-1-base` @ 5e44b0ea26376a176360f87831124e018f876d96.
The LaBraM weights (`braindecode/labram-pretrained`) are loaded from the hub default; no revision is pinned in the project's extraction script, so none is invented here (pass `revision=` to pin one).
Research code, not a medical device.
"""
from __future__ import annotations

import warnings
from fractions import Fraction
from typing import Any, Sequence

import numpy as np

CBRAMOD_ID = "braindecode/cbramod-pretrained"
CBRAMOD_REVISION = "20102c9bf86fe1112e9d0542b33315bd0c5bbc94"
CBRAMOD_LEJEPA_REPO = "listeningpost/steadystate-eeg"
CBRAMOD_LEJEPA_FILE = "cbramod-lejepa/encoder.safetensors"
LABRAM_ID = "braindecode/labram-pretrained"
LABRAM_REVISION: str | None = None
MOMENT_ID = "AutonLab/MOMENT-1-base"
MOMENT_REVISION = "5e44b0ea26376a176360f87831124e018f876d96"

CBRAMOD_SFREQ, CBRAMOD_BAND = 200, (0.3, 35.0)  # zero-phase FIR band-pass, 200 Hz, divided by 100 uV
LABRAM_SFREQ, LABRAM_MAX_SEC = 200, 15.0  # LaBraM's position table holds 15 one-second patches: a longer epoch is embedded in halves and averaged
MOMENT_STEPS = 512  # MOMENT reads 512 time steps
LONG_FILE_SEC = 7200.0  # a file longer than this is embedded in segments

# the 18 longitudinal bipolar pairs CHB-MIT uses, formed by subtraction from a referential recording (the Siena / Helsinki montage)
SIENA_PAIRS: tuple[str, ...] = ("FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ")
# the old 10-20 names to the current ones (T7 = T3, P7 = T5, T8 = T4, P8 = T6)
CHANNEL_ALIAS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
ELECTRODES_19: tuple[str, ...] = ("FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "CZ", "C4", "T8", "P7", "P3", "PZ", "P4", "P8", "O1", "O2")
_REF_SUFFIXES = ("-REF", "-LE", "-AR", "-RE", "-AV", "-AVG", "-M1", "-M2", "-A1", "-A2")  # -REF / -LE / -AR are the Temple (TUH) reference tags: common reference, linked ears, averaged reference


def _need(module: str, extra: str, what: str):
    """lazy import with an actionable error"""
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as e:  # pragma: no cover - exercised with the module blocked in the tests
        raise ImportError(f"{what} needs the optional package '{module}': install it with `pip install listeningpost-steadystate[{extra}]` ({e})") from e


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# pure NumPy / SciPy helpers (no heavy imports; unit-tested on synthetic waveforms)
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------


def canonical_electrode(name: str) -> str:
    """'EEG Fp1-Ref' / 'Fp1' / 'T3' -> 'FP1' / 'FP1' / 'T7': upper case, 'EEG' prefix and reference suffix removed, old 10-20 names mapped to the current ones"""
    n = name.upper().replace("EEG", "").strip(" _.")
    for suf in _REF_SUFFIXES:
        if n.endswith(suf):
            n = n[: -len(suf)]
    n = n.strip(" _-.")
    return CHANNEL_ALIAS.get(n, n)


class ChannelSelectionError(ValueError):
    """the recording does not hold the channels the montage needs (a ValueError, so existing handlers keep working)"""


def normalize_temple_channels(ch_names: Sequence[str]) -> dict[str, Any]:
    """Temple University Hospital (TUSZ / TUAR / TUEG) channel names -> the 19 canonical 10-20 electrodes.

    TUH EDFs are referential and name channels like 'EEG FP1-REF', 'EEG FP1-LE', 'EEG FP1-AR', 'EEG T3-REF' (T3/T4/T5/T6 are T7/T8/P7/P8). Everything that is not one of the 19 electrodes (EKG, EMG, photic, resp,
    'EEG 26-REF', 'EEG SP1-REF', A1 / A2, T1 / T2, ...) is dropped, not an error. Returns {"electrodes": {canonical: source index}, "dropped": [names], "missing": [canonical electrodes not found], "reference": 'REF' | 'LE' | 'AR' | None
    (the tag found, 'mixed' when files disagree)}. Of several channels for one electrode the one with the smallest name wins (deterministic). Nothing is raised here; `select_montage` (and so `embed_eeg`) raises when too few remain."""
    by: dict[str, int] = {}; dropped: list[str] = []; tags: set[str] = set()
    for k, ch in enumerate(ch_names):
        c = canonical_electrode(ch)
        if c not in ELECTRODES_19:
            dropped.append(ch); continue
        for tag in ("REF", "LE", "AR"):
            if ch.upper().strip().endswith("-" + tag):
                tags.add(tag)
        if c not in by or ch < ch_names[by[c]]:
            if c in by:
                dropped.append(ch_names[by[c]])
            by[c] = k
        else:
            dropped.append(ch)
    ref = None if not tags else (next(iter(tags)) if len(tags) == 1 else "mixed")
    return {"electrodes": {e: by[e] for e in ELECTRODES_19 if e in by}, "dropped": dropped, "missing": [e for e in ELECTRODES_19 if e not in by], "reference": ref}


def parse_bipolar(name: str) -> str | None:
    """'FP1-F7', 'EEG T3-T5', 'T8-P8-0' (the same pair stored twice in CHB-MIT) -> 'FP1-F7' / 'T7-P7' / 'T8-P8'; None when the name is not a pair of scalp electrodes"""
    parts = name.upper().replace("EEG", "").strip(" _").split("-")
    if len(parts) == 3 and parts[2].strip().isdigit():
        parts = parts[:2]
    parts = [CHANNEL_ALIAS.get(x.strip(), x.strip()) for x in parts]
    ok = set(ELECTRODES_19) | {"FPZ", "OZ"}
    return "-".join(parts) if len(parts) == 2 and all(x in ok for x in parts) else None


def select_montage(ch_names: Sequence[str], montage: str = "bipolar18") -> tuple[list[int], list[tuple[int, int] | None], list[str]]:
    """Which recording channels make the montage. Returns (source indices, pair indices, output names): for 'bipolar18' every output channel is either an already-bipolar recording channel (pair None) or the subtraction
    of two referential channels (pair = (a, b)); for 'electrodes19' the 19 referential electrodes. Deterministic: of several channels for the same target the one with the smallest name wins. Raises ValueError naming what is missing."""
    names = list(ch_names)
    if montage == "electrodes19":
        by = {}
        for k, ch in enumerate(names):
            c = canonical_electrode(ch)
            if c in ELECTRODES_19 and (c not in by or ch < names[by[c]]):
                by[c] = k
        miss = [e for e in ELECTRODES_19 if e not in by]
        if miss:
            raise ChannelSelectionError(f"only {len(ELECTRODES_19) - len(miss)} of the {len(ELECTRODES_19)} required 10-20 electrodes are in the recording: missing {miss}; channels {names}")
        return [by[e] for e in ELECTRODES_19], [None] * len(ELECTRODES_19), list(ELECTRODES_19)
    if montage != "bipolar18":
        raise ValueError(f"unknown montage {montage!r} (bipolar18 | electrodes19)")
    pairs_present: dict[str, int] = {}
    for k, ch in enumerate(names):
        b = parse_bipolar(ch)
        if b is not None and (b not in pairs_present or ch < names[pairs_present[b]]):
            pairs_present[b] = k
    if all(p in pairs_present for p in SIENA_PAIRS):
        return [pairs_present[p] for p in SIENA_PAIRS], [None] * len(SIENA_PAIRS), list(SIENA_PAIRS)
    ref: dict[str, int] = {}
    for k, ch in enumerate(names):
        c = canonical_electrode(ch)
        if c in ELECTRODES_19 and (c not in ref or ch < names[ref[c]]):
            ref[c] = k
    need = sorted({e for p in SIENA_PAIRS for e in p.split("-")})
    miss = [e for e in need if e not in ref]
    if miss:
        raise ChannelSelectionError(f"only {len(need) - len(miss)} of the {len(need)} electrodes the 18 bipolar pairs need are in the recording (and the pairs themselves are not recorded): missing {miss}; channels {names}")
    src, pr = [], []
    for p in SIENA_PAIRS:
        a, b = p.split("-"); src.append(ref[a]); pr.append((ref[a], ref[b]))
    return src, pr, list(SIENA_PAIRS)


def apply_montage(data: np.ndarray, pairs: list[tuple[int, int] | None], src: list[int]) -> np.ndarray:
    """[C, T] recording -> [n_out, T]: subtraction for referential pairs, the channel itself otherwise"""
    return np.stack([data[s] if p is None else data[p[0]] - data[p[1]] for s, p in zip(src, pairs)])


def plan_segments(n_samples: int, fs: float, window_sec: float, segment_sec: float = 3600.0, margin_sec: float = 30.0, long_file_sec: float = LONG_FILE_SEC) -> list[dict[str, Any]]:
    """Cut a recording into segments that hold a WHOLE number of non-overlapping windows. A file of at most `long_file_sec` is one segment without margin; a longer one is cut into segments of `segment_sec`
    (rounded down to whole windows), each read with `margin_sec` of extra signal on both sides (inside the file) so a zero-phase filter is unaffected at the cut points. Returns dicts with first_window, n_windows,
    start_sec / stop_sec (the windows' span) and read_start_sec / read_stop_sec (what to read, margin included)."""
    n_win = int(np.floor(n_samples / fs / window_sec + 1e-9)); dur = n_samples / fs
    if n_win <= 0:
        return []
    if dur <= long_file_sec:
        return [{"first_window": 0, "n_windows": n_win, "start_sec": 0.0, "stop_sec": n_win * window_sec, "read_start_sec": 0.0, "read_stop_sec": min(dur, n_win * window_sec)}]
    per = max(1, int(np.floor(segment_sec / window_sec))); out = []
    for w0 in range(0, n_win, per):
        k = min(per, n_win - w0); a, b = w0 * window_sec, (w0 + k) * window_sec
        out.append({"first_window": w0, "n_windows": k, "start_sec": a, "stop_sec": b, "read_start_sec": max(0.0, a - margin_sec), "read_stop_sec": min(dur, b + margin_sec)})
    return out


def mask_dropout_slots(x: np.ndarray, max_missing: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x [N, C, T] with NaN / inf = sensor dropout -> (x_filled, step_mask, present). A slot (window, channel) with more than `max_missing` of its samples missing is ABSENT (present = 0; the encoder is not run on it,
    its embedding is zeros instead of NaN); otherwise missing samples are linearly interpolated (nearest at the ends) and step_mask is 0 where the source was missing."""
    x = np.asarray(x, np.float64)
    if x.ndim != 3:
        raise ValueError("x must be [N, C, T]")
    bad = ~np.isfinite(x); frac = bad.mean(-1); present = (frac <= max_missing).astype(np.float32)
    filled = np.zeros_like(x); idx = np.arange(x.shape[-1])
    for n in range(x.shape[0]):
        for c in range(x.shape[1]):
            row = x[n, c]; b = bad[n, c]
            if b.all():
                continue
            filled[n, c] = np.interp(idx, idx[~b], row[~b]) if b.any() else row
    absent = present == 0
    filled[absent] = 0.0                       # an absent slot is never embedded: zeros, not half-interpolated noise
    mask = (~bad).astype(np.float32); mask[absent] = 0.0
    return filled, mask, present


def resample_steps(x: np.ndarray, fs: float, window_sec: float, n_steps: int = MOMENT_STEPS) -> np.ndarray:
    """anti-aliased polyphase resample of [..., T] (T = fs * window_sec samples) to exactly n_steps along the last axis"""
    from scipy.signal import resample_poly

    ratio = Fraction(n_steps / (fs * window_sec)).limit_denominator(2000)
    y = resample_poly(np.asarray(x, np.float64), ratio.numerator, ratio.denominator, axis=-1)
    if y.shape[-1] > n_steps:
        y = y[..., :n_steps]
    elif y.shape[-1] < n_steps:
        y = np.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, n_steps - y.shape[-1])], mode="edge")
    return y


def _erank(z: np.ndarray) -> float:
    z = z.astype(np.float64) - z.astype(np.float64).mean(0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False) ** 2
    if not np.isfinite(s).all() or s.sum() <= 0:
        return float("nan")
    p = s / s.sum(); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def representation_health(h: np.ndarray, max_rows: int = 20000) -> dict[str, float | int | bool]:
    """effective_rank_raw / effective_rank_z (exp of the entropy of the squared singular values of the centred, resp. z-scored, matrix) and relative_spread = mean(std) / (mean|mean| + 1e-9); `collapsed` is True for
    non-finite values, relative_spread <= 1e-2 or effective_rank_raw < 2. Rows above `max_rows` are subsampled evenly (deterministic)."""
    h = np.asarray(h)
    if len(h) > max_rows:
        h = h[np.linspace(0, len(h) - 1, max_rows).astype(np.int64)]
    h64 = h.astype(np.float64)
    if h64.ndim != 2 or len(h64) < 2:
        return {"effective_rank_raw": float("nan"), "effective_rank_z": float("nan"), "relative_spread": float("nan"), "n_rows": int(len(h64)), "dim": int(h64.shape[-1]) if h64.ndim == 2 else 0, "collapsed": True}
    finite = bool(np.isfinite(h64).all()); er = _erank(h64) if finite else float("nan")
    erz = _erank((h64 - h64.mean(0)) / (h64.std(0) + 1e-6)) if finite else float("nan")
    spread = float(h64.std(0).mean() / (np.abs(h64.mean(0)).mean() + 1e-9)) if finite else float("nan")
    return {"effective_rank_raw": er, "effective_rank_z": erz, "relative_spread": spread, "n_rows": int(len(h64)), "dim": int(h64.shape[1]), "collapsed": bool((not finite) or spread <= 1e-2 or not er >= 2.0)}


def _pick_device(device: str) -> str:
    if device != "auto":
        return device
    torch = _need("torch", "biosignal", "device selection")
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# EEG: CBraMod / LaBraM
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------


def _find_blocks(model: Any) -> list[Any] | None:
    """transformer blocks in order (class name ending in 'Block' with no Block children, else a ModuleList of >= 4); the 01_extract_embeddings.py rule"""
    torch = _need("torch", "biosignal", "layer taps")
    named = [(n, m) for n, m in model.named_modules() if type(m).__name__.endswith("Block") and not any(type(c).__name__.endswith("Block") for c in m.children())]
    if len(named) >= 4:
        return [m for _, m in named]
    for _, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) >= 4:
            return list(m)
    return None


class _EegEncoder:
    """a frozen encoder with one method: windows [B, C, T] float32 (already at the encoder's sampling rate and scale) -> (h [B, D], h_layers [B, 3, Db] | None)"""

    def __init__(self, name: str, ckpt_path: str | None, device: str, revision: str | None, ch_names: list[str]) -> None:
        torch = _need("torch", "biosignal", "embed_eeg"); bd = _need("braindecode.models", "biosignal", "embed_eeg")
        self.name, self.device, self.ch_names, self._torch = name, device, ch_names, torch
        is_cbramod = name in ("cbramod", "cbramod-lejepa")
        if is_cbramod:
            if device == "cuda":  # the CUDA fix CBraMod needs (no cuDNN SDPA)
                torch.backends.cuda.enable_cudnn_sdp(False)
            self.model = bd.CBraMod.from_pretrained(CBRAMOD_ID, revision=CBRAMOD_REVISION if name == "cbramod-lejepa" else (revision or CBRAMOD_REVISION))
            if name == "cbramod-lejepa":
                if ckpt_path is None:
                    hub = _need("huggingface_hub", "biosignal", "embed_eeg")
                    ckpt_path = hub.hf_hub_download(CBRAMOD_LEJEPA_REPO, CBRAMOD_LEJEPA_FILE, revision=revision)
                self.id, self.revision = f"{CBRAMOD_LEJEPA_REPO}/cbramod-lejepa", revision
            else:
                self.id, self.revision = CBRAMOD_ID, revision or CBRAMOD_REVISION
        elif name == "labram":
            self.model = bd.Labram.from_pretrained(LABRAM_ID, **({"revision": revision} if (revision or LABRAM_REVISION) else {}))
            self.id, self.revision = LABRAM_ID, revision or LABRAM_REVISION
        else:
            raise ValueError(f"unknown EEG encoder {name!r} (cbramod | cbramod-lejepa | labram)")
        if ckpt_path:
            if str(ckpt_path).endswith(".safetensors"):
                from safetensors.torch import load_file
                state = load_file(str(ckpt_path), device="cpu")
            else:
                state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state)
            if name != "cbramod-lejepa":
                self.id += f"+custom({ckpt_path})"
        self.model = self.model.to(device).eval()
        blocks = _find_blocks(self.model.encoder if is_cbramod and hasattr(self.model, "encoder") else self.model)
        self.captured: dict[int, Any] = {}; self.handles = []
        if blocks is not None and len(blocks) >= 8:
            for key in (-1, -4, -8):
                self.handles.append(blocks[key].register_forward_hook(self._hook(key)))

    def _hook(self, key: int):
        def f(_m, _i, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            self.captured[key] = t.detach().float().cpu()
        return f

    def _pool(self, batch: int) -> np.ndarray | None:
        if len(self.captured) != 3:
            return None
        pooled = []
        for k in (-1, -4, -8):  # deepest first
            t = self.captured[k]; pooled.append(t.reshape(batch, -1, t.shape[-1]).mean(1).numpy())
        return np.stack(pooled, axis=1).astype(np.float32)

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        torch = self._torch; self.captured.clear()
        with torch.no_grad():
            t = torch.tensor(x, dtype=torch.float32, device=self.device)
            if self.name in ("cbramod", "cbramod-lejepa"):
                feats = self.model(t, return_features=True)["features"]  # [B, C, patches, 200]
                h = feats.mean(dim=(1, 2)).float().cpu().numpy()
            else:
                out = self.model(t, ch_names=self.ch_names, return_features=True)
                h = out["embedding"].float().cpu().numpy()
            return h.astype(np.float32), self._pool(len(x))


def _load_encoder(name: str, ckpt_path: str | None, device: str, revision: str | None, ch_names: list[str]) -> _EegEncoder:
    """the one place a model is built (tests replace this function with a synthetic encoder: no download in pytest)"""
    return _EegEncoder(name, ckpt_path, device, revision, ch_names)


def embed_eeg(raw_or_edf_path: Any, *, encoder: str = "cbramod", window_sec: float = 8.0, montage: str = "bipolar18", ckpt_path: str | None = None, device: str = "auto", segment_sec: float = 3600.0,
              margin_sec: float = 30.0, batch_size: int = 64, revision: str | None = None) -> dict[str, Any]:
    """Embed non-overlapping `window_sec` windows of an EEG recording (an EDF path or an mne Raw).

    encoder   'cbramod' (default; BSD-3, pinned revision, 200-d), 'cbramod-lejepa' (BSD-3, Good-View LeJEPA sleep-adapted CBraMod, 200-d), or 'labram' (BSD-3, 200-d). CBraMod defaults to the 18 bipolar pairs (SIENA_PAIRS: taken as recorded when present, else formed by subtraction from
              the referential electrodes; T3/T4/T5/T6 are T7/T8/P7/P8); LaBraM to the 19 referential electrodes (montage='electrodes19'). CBraMod reads 1 s patches, so window_sec must be a whole number of seconds.
    Temple (TUSZ / TUAR / TUEG) EDFs work as they are: 'EEG FP1-REF' / '-LE' / '-AR' names are normalised (T3/T4/T5/T6 -> T7/T8/P7/P8), the referential recording is turned into the 18 bipolar pairs by subtraction, extra
              channels (EKG, EMG, photic, numbered, A1/A2, ...) are dropped, and `ChannelSelectionError` (a ValueError) is raised when required electrodes are missing.
    ckpt_path an adapted state dict (.safetensors or .pt) of the same architecture (e.g. a local LeJEPA-adapted CBraMod); for encoder='cbramod-lejepa' this defaults to downloading cbramod-lejepa/encoder.safetensors from listeningpost/steadystate-eeg.
    segment_sec / margin_sec  a file longer than 2 h is embedded in segments of whole windows (default 1 h), each read with `margin_sec` of extra signal on both sides so the zero-phase band-pass is unaffected at the
              cut points (memory stays bounded for overnight recordings).
    Returns {"h": [N, D], "h_layers": [N, 3, Db] | None (deepest first), "t_start": [N] seconds, "channels", "window_sec", "health", "encoder_id", "revision", "n_flat"}; warns when the embedding matrix is collapsed.
    """
    mne = _need("mne", "biosignal", "embed_eeg")
    if window_sec <= 0 or abs(window_sec - round(window_sec)) > 1e-9:
        raise ValueError("window_sec must be a whole number of seconds (the encoders read 1 s patches)")
    if encoder == "labram" and montage == "bipolar18":
        montage = "electrodes19"
    dev = _pick_device(device)
    raw = raw_or_edf_path.copy() if isinstance(raw_or_edf_path, mne.io.BaseRaw) else mne.io.read_raw_edf(raw_or_edf_path, preload=False, verbose="ERROR")
    src, pairs, out_names = select_montage(raw.ch_names, montage)
    sf = float(raw.info["sfreq"]); n_samples = int(raw.n_times)
    segs = plan_segments(n_samples, sf, window_sec, segment_sec, margin_sec, long_file_sec=LONG_FILE_SEC)
    if not segs:
        raise ValueError(f"recording shorter than one {window_sec} s window")
    target_sf = CBRAMOD_SFREQ if encoder in ("cbramod", "cbramod-lejepa") else LABRAM_SFREQ
    enc = _load_encoder(encoder, ckpt_path, dev, revision, out_names if montage == "electrodes19" else list(out_names))
    need_idx = sorted({i for s, p in zip(src, pairs) for i in ((s,) if p is None else p)}); hs, ls, ts = [], [], []; n_flat = 0
    for seg in segs:
        r = raw.copy().pick(list(np.array(raw.ch_names)[need_idx])).crop(seg["read_start_sec"], min(seg["read_stop_sec"], (n_samples - 1) / sf), include_tmax=True).load_data(verbose="ERROR")
        remap = {orig: k for k, orig in enumerate(need_idx)}
        data = apply_montage(r.get_data(), [None if p is None else (remap[p[0]], remap[p[1]]) for p in pairs], [remap[s] for s in src])
        info = mne.create_info(out_names, sf, "eeg"); rr = mne.io.RawArray(data, info, verbose="ERROR")
        if encoder in ("cbramod", "cbramod-lejepa"):
            rr.filter(CBRAMOD_BAND[0], CBRAMOD_BAND[1], fir_design="firwin", verbose="ERROR")
        else:
            rr.filter(0.1, min(75.0, 0.45 * sf), verbose="ERROR")
        rr.resample(target_sf, verbose="ERROR")
        sig = (rr.get_data() * 1e6 / 100.0).astype(np.float32)  # volts -> microvolts -> the encoders' 100 uV unit
        off = int(round((seg["start_sec"] - seg["read_start_sec"]) * target_sf)); nw = int(round(window_sec * target_sf))
        wins = []
        for k in range(seg["n_windows"]):
            i0 = off + k * nw; w = sig[:, i0 : i0 + nw]
            if w.shape[1] < nw:
                w = np.pad(w, ((0, 0), (0, nw - w.shape[1])))
            wins.append(w)
        X = np.stack(wins); n_flat += int((X.std(axis=2) < 1e-7).any(axis=1).sum())
        if encoder == "labram" and window_sec > LABRAM_MAX_SEC:
            parts = int(np.ceil(window_sec / LABRAM_MAX_SEC)); sub = X.shape[-1] // parts
            for b0 in range(0, len(X), batch_size):
                outs = [enc(X[b0 : b0 + batch_size, :, p * sub : (p + 1) * sub]) for p in range(parts)]
                hs.append(np.mean([o[0] for o in outs], 0)); ls.append(None if outs[0][1] is None else np.mean([o[1] for o in outs], 0))
        else:
            for b0 in range(0, len(X), batch_size):
                h, hl = enc(X[b0 : b0 + batch_size]); hs.append(h); ls.append(hl)
        ts.append(seg["start_sec"] + window_sec * np.arange(seg["n_windows"]))
    h = np.concatenate(hs); h_layers = None if any(x is None for x in ls) else np.concatenate(ls)
    health = representation_health(h)
    if health["collapsed"]:
        warnings.warn(f"the {encoder} embedding matrix is collapsed (effective_rank_raw {health['effective_rank_raw']:.2f}, relative_spread {health['relative_spread']:.3g}); check the channels, units and filtering", RuntimeWarning, stacklevel=2)
    return {"h": h, "h_layers": h_layers, "t_start": np.concatenate(ts), "channels": list(out_names), "window_sec": float(window_sec), "health": health, "encoder_id": enc.id, "revision": enc.revision, "n_flat": n_flat}


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# time series: MOMENT
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------


def _load_moment(device: str, revision: str):
    """the one place MOMENT is built (replaced in tests)"""
    mf = _need("momentfm", "timeseries", "embed_timeseries"); torch = _need("torch", "timeseries", "embed_timeseries")
    model = mf.MOMENTPipeline.from_pretrained(MOMENT_ID, revision=revision, model_kwargs={"task_name": "embedding"}); model.init(); model.eval()
    return model.to(device), torch


def embed_timeseries(x: np.ndarray, fs: float, *, encoder: str = "moment-base", window_sec: float = 10.0, device: str = "auto", batch_size: int = 16, t_start: np.ndarray | None = None,
                     max_missing: float = 0.5, revision: str | None = None) -> dict[str, Any]:
    """Embed windows of any multivariate waveform with the frozen MOMENT-1-base encoder.

    x         [N, C, T] windows of `window_sec` seconds sampled at `fs`, or one [C, T] window (a 1-D vector is one channel). NaN / inf are sensor dropout.
    Each channel is a SLOT: anti-aliased polyphase resample to 512 steps (missing samples interpolated, and passed to MOMENT as an input mask), one 768-d embedding per slot, slots concatenated in channel order so channel
    identity is preserved. A slot with more than `max_missing` (default 50%) of its samples missing is ABSENT: its embedding is zeros and its presence flag 0 (instead of a NaN crash). The returned h is
    [N, C * 768 + C] = the slot embeddings followed by the C presence flags.
    Returns {"h", "slots" [N, C, 768], "present" [N, C], "t_start", "window_sec", "health", "encoder_id", "revision"}; warns when h is collapsed.
    """
    if encoder != "moment-base":
        raise ValueError("only encoder='moment-base' is available")
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[None, None]
    elif x.ndim == 2:
        x = x[None]
    if x.ndim != 3:
        raise ValueError("x must be [N, C, T], [C, T] or [T]")
    n, c, t = x.shape
    if abs(t - fs * window_sec) > 1.0:
        raise ValueError(f"windows hold {t} samples but fs * window_sec = {fs * window_sec:g}")
    filled, mask, present = mask_dropout_slots(x, max_missing)
    steps = resample_steps(filled, fs, window_sec, MOMENT_STEPS).astype(np.float32); m = (resample_steps(1.0 - mask, fs, window_sec, MOMENT_STEPS) < 0.5).astype(np.float32)
    rev = revision or MOMENT_REVISION; dev = _pick_device(device); model, torch = _load_moment(dev, rev)
    slots = np.zeros((n, c, 768), np.float32); todo = [(i, j) for i in range(n) for j in range(c) if present[i, j] > 0]
    with torch.no_grad():
        for b0 in range(0, len(todo), batch_size):
            part = todo[b0 : b0 + batch_size]
            xb = torch.from_numpy(np.stack([steps[i, j] for i, j in part])[:, None, :]).to(dev); mb = torch.from_numpy(np.stack([m[i, j] for i, j in part])).to(dev)
            emb = model(x_enc=xb, input_mask=mb).embeddings.float().cpu().numpy()
            for (i, j), e in zip(part, emb):
                slots[i, j] = e
    bad = ~np.isfinite(slots).all(-1)
    if bad.any():  # a non-finite embedding is treated like a dropout: zeros and presence 0, never propagated
        slots[bad] = 0.0; present[bad] = 0.0
    h = np.concatenate([slots.reshape(n, -1), present], axis=1)
    ts = (np.arange(n) * window_sec) if t_start is None else np.asarray(t_start, np.float64)
    health = representation_health(h)
    if health["collapsed"]:
        warnings.warn(f"the MOMENT embedding matrix is collapsed (effective_rank_raw {health['effective_rank_raw']:.2f}, relative_spread {health['relative_spread']:.3g}); check the units and the windowing", RuntimeWarning, stacklevel=2)
    return {"h": h, "slots": slots, "present": present, "t_start": ts, "window_sec": float(window_sec), "health": health, "encoder_id": MOMENT_ID, "revision": rev}
