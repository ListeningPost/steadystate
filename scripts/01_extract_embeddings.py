#!/usr/bin/env python3
"""Day 1 GPU script: Extract and cache frozen multi-layer embeddings for public EEG cohorts.

Output shard schema per subject (`<out_dir>/<encoder>/<dataset>/<subject_id>.npz`):
  h_last:        float32 [N, D]     final-layer pooled hidden vector
  h_layers:      float32 [N, 3, Db]  RAW mean-pooled blocks [-1, -4, -8] (not normalised: the benchmark treats h_last and the layers identically)
  y:             int64   [N]        integer class label
  session_id:    int64   [N]        monotone session / recording index
  timestamp_sec: float64 [N]        strict chronological window start time in seconds
  subject_id:    str                scalar subject identifier
  option_keys:   str     [C]        ordered class names
  encoder_id:    str                exact HuggingFace / repo model ID
  encoder_sha256: str               deterministic hash of encoder state dict / revision

Usage:
  python scripts/01_extract_embeddings.py --encoder universal-brain --dataset sleep-edf --out-dir data/embeddings
  python scripts/01_extract_embeddings.py --encoder universal-brain --dataset chb-mit --out-dir data/embeddings
  python scripts/01_extract_embeddings.py --encoder labram --dataset sleep-edf --out-dir data/embeddings
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


DATASET_META: dict[str, dict[str, Any]] = {
    "chb-mit": {
        "option_keys": ["non_seizure", "seizure"],
        "critical_classes": [1],
        "window_sec": 8.0,
    },
    "sleep-edf": {
        "option_keys": ["Wake", "N1", "N2", "N3", "REM"],
        "critical_classes": [1],  # N1 minority class
        "window_sec": 30.0,
    },
    "siena": {
        "option_keys": ["non_seizure", "seizure"],
        "critical_classes": [1],
        "window_sec": 8.0,
    },
    "helsinki": {
        "option_keys": ["non_seizure", "seizure"],
        "critical_classes": [1],
        "window_sec": 8.0,
    },
    "bcic-iv-2a": {
        "option_keys": ["left_hand", "right_hand", "feet", "tongue"],
        "critical_classes": [],
        "window_sec": 4.0,
    },
}


def encoder_fingerprint(model: torch.nn.Module, encoder_id: str) -> str:
    """Stable SHA-256 fingerprint over encoder ID + parameter shapes/first values."""
    h = hashlib.sha256()
    h.update(encoder_id.encode("utf-8"))
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(str(tuple(p.shape)).encode("utf-8"))
        sample = p.detach().float().cpu().flatten()[:8].numpy().tobytes()
        h.update(sample)
    return h.hexdigest()


class MultiLayerTap:
    """Attaches lightweight forward hooks to transformer blocks [-1, -4, -8] for multi-layer h extraction."""

    def __init__(self, model: torch.nn.Module, layer_indices: tuple[int, ...] = (-1, -4, -8)) -> None:
        self.captured: dict[int, torch.Tensor] = {}
        self.handles: list[Any] = []
        blocks = self._find_blocks(model)
        if blocks is None:
            return
        n = len(blocks)
        for idx in layer_indices:
            resolved = n + idx if idx < 0 else idx
            if 0 <= resolved < n:
                self.handles.append(blocks[resolved].register_forward_hook(self._make_hook(idx)))

    @staticmethod
    def _find_blocks(model: torch.nn.Module) -> list[torch.nn.Module] | None:
        """The transformer blocks in order. universal-brain keeps them in a plain container (model.model.encoder.layers.N, no ModuleList), so match by class name first; LaBraM has a `blocks` ModuleList."""
        named = [(n, m) for n, m in model.named_modules() if type(m).__name__.endswith("Block") and not any(type(c).__name__.endswith("Block") for c in m.children())]
        if len(named) >= 4:
            return [m for _, m in named]
        for attr in ("blocks", "layers", "encoder_layers"):
            found = getattr(model, attr, None)
            if isinstance(found, (torch.nn.ModuleList, list)) and len(found) >= 4:
                return list(found)
        for _, m in model.named_modules():
            if isinstance(m, torch.nn.ModuleList) and len(m) >= 4:
                return list(m)
        return None

    def _make_hook(self, key: int):
        def _hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, (tuple, list)) else out
            if isinstance(t, torch.Tensor):
                self.captured[key] = t.detach().float().cpu()  # raw block output: pooled per window by pool_blocks() once the batch size and token count are known

        return _hook

    def pool_blocks(self, batch: int) -> list[np.ndarray]:
        """[B, D] per tapped block, deepest first. universal-brain lays every window of a batch out as one flattened token sequence ([1, B*T, D] where T includes a few auxiliary tokens the final encoder output drops: 372 against 368 on CHB-MIT), so the block output is reshaped to [B, T, D]
        and averaged over ALL of a window's tokens. The last tapped block's pool therefore differs slightly from h_last (which averages the 368 output tokens): h_layers are raw block pools, kept apart from h_last."""
        pooled = []
        for k in sorted(self.captured, reverse=True):
            t = self.captured[k]
            d = t.shape[-1]
            if t.numel() % (batch * d):
                raise RuntimeError(f"block {k} output {tuple(t.shape)} does not split into {batch} windows of D={d}")
            pooled.append(t.reshape(batch, -1, d).mean(dim=1).numpy())
        return pooled

    def clear(self) -> None:
        self.captured.clear()

    def close(self) -> None:
        for h in self.handles:
            h.remove()


LABRAM_SFREQ = 200
LABRAM_MAX_SEC = 15.0  # LaBraM's temporal position table holds 15 patches of 1 s: a longer epoch is embedded in halves and averaged


def _canonical(name: str) -> str | None:
    """Nearest LaBraM electrode for a recording channel. A bipolar derivation ('FP1-F7', 'EEG Fpz-Cz') takes its first electrode: an APPROXIMATION (LaBraM was pretrained on referenced electrodes), stated in the paper."""
    from braindecode.models.labram import LABRAM_CHANNEL_ORDER

    n = name.upper().replace("EEG", "").strip(" -_")
    first = n.split("-")[0].strip()
    return first if first in LABRAM_CHANNEL_ORDER else None


CBRAMOD_ID = "braindecode/cbramod-pretrained"
CBRAMOD_REV = "20102c9bf86fe1112e9d0542b33315bd0c5bbc94"  # pinned: BSD-3-Clause weights (checked against the model card), 4.9M parameters, 200-d output
CBRAMOD_SFREQ = 200
CBRAMOD_BAND = (0.3, 35.0)  # zero-phase FIR band-pass (mne firwin), then resampled to 200 Hz and divided by 100 uV
SJEPA_ID = "braindecode/signal-jepa_without-chans"
SJEPA_REV = "45c52eae35da2e574a93d421bccd0647dc4985d6"  # pinned: MIT weights (model card and licence tag, checked 2026-12-14), 3.46M parameters, 64-d tokens; pretrained on Lee2019 (62 channels, 128 Hz), not on clinical EEG
SJEPA_SFREQ = 128
SJEPA_BAND = (0.5, 40.0)  # zero-phase FIR band-pass, then 128 Hz, divided by 100 uV (a fixed constant: keeps amplitude information, which separates artifacts and seizures). The model card does not state the pretraining preprocessing; this choice is documented, not verified.
BIPOLAR_ENCODERS = ("cbramod", "signal-jepa")  # encoders that take the patient's bipolar pairs as channels
_SCALP = {"FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8", "FZ", "CZ", "PZ", "T3", "T4", "T5", "T6", "FPZ", "OZ"}


def _bipolar(name: str) -> str | None:
    """A CHB-MIT bipolar derivation ('FP1-F7', and 'T8-P8-0' / 'T8-P8-1', the same pair stored twice) as 'FP1-F7'; None for anything that is not a pair of scalp electrodes (ECG, VNS, the empty '-' channel)."""
    parts = name.upper().replace("EEG", "").strip(" _").split("-")
    if len(parts) == 3 and parts[2].isdigit():
        parts = parts[:2]
    parts = [x.strip() for x in parts]
    return "-".join(parts) if len(parts) == 2 and all(x in _SCALP for x in parts) else None


def _cuda_workarounds() -> None:
    """The two CUDA fixes CBraMod needs (found by galilai-group/platonic-reasoning): no cuDNN SDPA, and libnvrtc-builtins loaded globally so rfft works. No-ops without CUDA."""
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.enable_cudnn_sdp(False)
    import ctypes
    import glob
    import site

    major = (torch.version.cuda or "12").split(".")[0]
    for root in site.getsitepackages():
        for lib in sorted(glob.glob(f"{root}/nvidia/*/lib/libnvrtc-builtins.so.{major}*")):
            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)


class Embedder:
    """One interface over the encoders: embed(path_or_raw, starts, duration, cache_key, electrodes) -> (h_last [B, D], h_layers [B, 3, Db])."""

    def __init__(self, encoder_name: str, device: str) -> None:
        self.name, self.device = encoder_name, device
        if encoder_name == "universal-brain":
            # universal_brain takes a release name ("xtiny" | "tiny" | "small" | "base") or a local checkpoint folder, NOT an hf:// URL (verified against the installed package, 2026-12-09)
            from universal_brain import load_encoder, load_processor  # type: ignore

            self.encoder_id = "facebook/universal-brain-base"
            self.processor = load_processor("base", device="eeg")
            self.encoder = load_encoder("base", device="eeg").to(device).eval()
        elif encoder_name == "labram":
            from braindecode.models import Labram  # type: ignore

            self.encoder_id = "braindecode/labram-pretrained"
            self.processor = None
            self.encoder = Labram.from_pretrained(self.encoder_id).to(device).eval()
            self._raw_cache: tuple[str, np.ndarray, list[str]] | None = None
        elif encoder_name == "cbramod":
            from braindecode.models import CBraMod  # type: ignore

            _cuda_workarounds()
            self.encoder_id = CBRAMOD_ID
            self.processor = None
            self.encoder = CBraMod.from_pretrained(CBRAMOD_ID, revision=CBRAMOD_REV)
            ckpt = os.environ.get("CBRAMOD_CKPT")  # a Good-View LeJEPA-adapted encoder (scripts/14_cbramod_lejepa.py): same architecture, adapted weights; the encoder id and digest say so
            if ckpt:
                self.encoder.load_state_dict(torch.load(ckpt, map_location="cpu"))
                self.encoder_id = f"{CBRAMOD_ID}+lejepa({Path(ckpt).parent.name})"
            self.encoder = self.encoder.to(device).eval()
            self._raw_cache = None
            self.n_flat = 0  # windows with a constant (flat / disconnected) channel: kept (the cohort must match the other encoders window for window) and counted
        elif encoder_name == "signal-jepa":
            self.encoder_id = SJEPA_ID
            self.processor = None
            self._raw_cache = None
            self.n_flat = 0
            self._sjepa: dict[tuple[tuple[str, ...], int], tuple[torch.nn.Module, MultiLayerTap]] = {}
            self.encoder = self._sjepa_model(("F3-C3", "C4-P4"), 8)[0]  # a reference instance: the weights are channel-set independent, the fingerprint is over them
        else:
            raise ValueError(f"Unknown encoder {encoder_name!r}")
        self.sha = encoder_fingerprint(self.encoder, f"{self.encoder_id}@{CBRAMOD_REV}" if encoder_name == "cbramod" else (f"{self.encoder_id}@{SJEPA_REV}" if encoder_name == "signal-jepa" else self.encoder_id))
        self.tap = MultiLayerTap(self.encoder.encoder if encoder_name == "cbramod" else self.encoder, (-1, -4, -8)) if encoder_name != "signal-jepa" else self._sjepa[(("F3-C3", "C4-P4"), 8)][1]

    def _sjepa_model(self, names: tuple[str, ...], n_sec: int = 8) -> tuple[torch.nn.Module, "MultiLayerTap"]:
        """One Signal-JEPA instance per channel set (its spatial encoding is built from channel positions at construction). Each bipolar pair is placed at the midpoint of its two electrodes in the standard 10-05 layout. The window length is also fixed at construction (8 s for CHB-MIT, 30 s for Sleep-EDF): one instance per (channel set, seconds)."""
        if (names, n_sec) not in self._sjepa:
            import mne
            from braindecode.models import SignalJEPA  # type: ignore

            pos = {k.upper(): v for k, v in mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"].items()}
            chs = [{"ch_name": n, "loc": ((pos[n.split("-")[0]] + pos[n.split("-")[1]]) / 2.0).tolist()} for n in names]
            model = SignalJEPA.from_pretrained(SJEPA_ID, revision=SJEPA_REV, chs_info=chs, n_times=int(n_sec * SJEPA_SFREQ), sfreq=float(SJEPA_SFREQ)).to(self.device).eval()
            self._sjepa[(names, n_sec)] = (model, MultiLayerTap(model.transformer.encoder, (-1, -4, -8)))
        return self._sjepa[(names, n_sec)]

    def _labram_signal(self, recording: Any, cache_key: str | None, electrodes: list[str] | None) -> tuple[np.ndarray, list[str]]:
        """The recording as a [C, T] LaBraM input (200 Hz, 0.1 mV units) and its electrode names. Cached on an EXPLICIT key only: keying on id(raw) is unsafe (a freed object's address is reused by the next one, which would silently hand back the previous recording's signal).
        Channel choice is deterministic: for each LaBraM electrode the channel with the smallest name whose first electrode it is ('FP1-F3' beats 'FP1-F7'), electrodes in sorted order; `electrodes` fixes the set (CHB-MIT: the patient's intersection over all files)."""
        import mne

        if cache_key is None:
            if isinstance(recording, mne.io.BaseRaw):
                raise ValueError("an mne Raw needs an explicit cache_key (never id(raw))")
            cache_key = str(recording)
        key = f"{cache_key}|{','.join(electrodes) if electrodes else '*'}"
        if self._raw_cache is not None and self._raw_cache[0] == key:
            return self._raw_cache[1], self._raw_cache[2]
        raw = recording.copy() if isinstance(recording, mne.io.BaseRaw) else mne.io.read_raw_edf(recording, preload=False, verbose="ERROR")
        by_electrode: dict[str, str] = {}
        for ch in raw.ch_names:
            c = _canonical(ch)
            if c is not None and (c not in by_electrode or ch < by_electrode[c]):
                by_electrode[c] = ch
        names = sorted(by_electrode) if electrodes is None else list(electrodes)
        missing = [n for n in names if n not in by_electrode]
        if missing or not names:
            raise ValueError(f"{cache_key}: electrodes {missing or 'none'} not in the recording's channels {raw.ch_names}")
        raw.pick([by_electrode[n] for n in names]).load_data(verbose="ERROR")
        raw.filter(0.1, min(75.0, 0.45 * raw.info["sfreq"]), verbose="ERROR")  # Sleep-EDF is sampled at 100 Hz: 75 Hz would be past Nyquist
        raw.resample(LABRAM_SFREQ, verbose="ERROR")
        data = raw.get_data() * 1e6 / 100.0  # volts -> microvolts -> LaBraM's 0.1 mV unit
        self._raw_cache = (key, data.astype(np.float32), names)
        return self._raw_cache[1], names

    def _cbramod_signal(self, recording: Any, cache_key: str | None, electrodes: list[str] | None) -> tuple[np.ndarray, list[str]]:
        """The recording as a [C, T] CBraMod input: band-passed 0.3-35 Hz (zero-phase FIR), 200 Hz, divided by 100 uV. CBraMod's convolutional positional encoding has no fixed channel identity, so a bipolar montage is used as recorded:
        CHB-MIT `electrodes` = the patient's bipolar pairs present in every file (sorted); Sleep-EDF takes its EEG channels. Cached on an explicit key only."""
        import mne

        if cache_key is None:
            if isinstance(recording, mne.io.BaseRaw):
                raise ValueError("an mne Raw needs an explicit cache_key (never id(raw))")
            cache_key = str(recording)
        key = f"{cache_key}|{','.join(electrodes) if electrodes else '*'}"
        if self._raw_cache is not None and self._raw_cache[0] == key:
            return self._raw_cache[1], self._raw_cache[2]
        raw = recording.copy() if isinstance(recording, mne.io.BaseRaw) else mne.io.read_raw_edf(recording, preload=False, verbose="ERROR")
        if electrodes is None:
            picks = sorted(ch for ch in raw.ch_names if ch.upper().startswith("EEG"))
            names = picks
        else:
            by_pair: dict[str, str] = {}
            for ch in raw.ch_names:
                b = _bipolar(ch)
                if b is not None and (b not in by_pair or ch < by_pair[b]):
                    by_pair[b] = ch
            missing = [n for n in electrodes if n not in by_pair]
            if missing:
                raise ValueError(f"{cache_key}: bipolar channels {missing} not in the recording's channels {raw.ch_names}")
            picks, names = [by_pair[n] for n in electrodes], list(electrodes)
        if not picks:
            raise ValueError(f"{cache_key}: no EEG channels among {raw.ch_names}")
        raw.pick(picks).load_data(verbose="ERROR")
        raw.filter(CBRAMOD_BAND[0], CBRAMOD_BAND[1], fir_design="firwin", verbose="ERROR")
        raw.resample(CBRAMOD_SFREQ, verbose="ERROR")
        data = raw.get_data() * 1e6 / 100.0
        self._raw_cache = (key, data.astype(np.float32), names)
        return self._raw_cache[1], names

    def _sjepa_signal(self, recording: Any, cache_key: str | None, electrodes: list[str] | None) -> tuple[np.ndarray, list[str]]:
        """[C, T] Signal-JEPA input: the CBraMod channel choice (CHB-MIT: the patient's bipolar pairs present in every file; Sleep-EDF: its EEG channels), band-passed, 128 Hz, divided by 100 uV."""
        import mne

        if cache_key is None:
            if isinstance(recording, mne.io.BaseRaw):
                raise ValueError("an mne Raw needs an explicit cache_key (never id(raw))")
            cache_key = str(recording)
        key = f"{cache_key}|{','.join(electrodes) if electrodes else '*'}"
        if self._raw_cache is not None and self._raw_cache[0] == key:
            return self._raw_cache[1], self._raw_cache[2]
        raw = recording.copy() if isinstance(recording, mne.io.BaseRaw) else mne.io.read_raw_edf(recording, preload=False, verbose="ERROR")
        if electrodes is None:
            picks = sorted(ch for ch in raw.ch_names if ch.upper().startswith("EEG") and _bipolar(ch) is not None)
            names = [_bipolar(ch) for ch in picks]
        else:
            by_pair: dict[str, str] = {}
            for ch in raw.ch_names:
                b = _bipolar(ch)
                if b is not None and (b not in by_pair or ch < by_pair[b]):
                    by_pair[b] = ch
            missing = [n for n in electrodes if n not in by_pair]
            if missing:
                raise ValueError(f"{cache_key}: bipolar channels {missing} not in the recording's channels {raw.ch_names}")
            picks, names = [by_pair[n] for n in electrodes], list(electrodes)
        if not picks:
            raise ValueError(f"{cache_key}: no EEG channel pairs among {raw.ch_names}")
        raw.pick(picks).load_data(verbose="ERROR")
        raw.filter(SJEPA_BAND[0], min(SJEPA_BAND[1], 0.45 * raw.info["sfreq"]), fir_design="firwin", verbose="ERROR")
        raw.resample(SJEPA_SFREQ, verbose="ERROR")
        data = raw.get_data() * 1e6 / 100.0
        self._raw_cache = (key, data.astype(np.float32), names)
        return self._raw_cache[1], names

    @torch.no_grad()
    def embed(self, recording: Any, starts: list[float], duration: float, cache_key: str | None = None, electrodes: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(h_last [B, D], h_layers [B, 3, D_block]). h_layers are the RAW per-window mean of the three tapped blocks (deepest first: -1, -4, -8), not normalised: the benchmark z-scores and normalises h_last and the layers the same way."""
        self.tap.clear()
        if self.name == "universal-brain":
            inputs = self.processor(recording, starts=list(starts), duration=duration)
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            out = self.encoder(**inputs)
            tok = out[0] if isinstance(out, (tuple, list)) else out
            h_last = (tok.mean(dim=1) if tok.ndim == 3 else tok).float().cpu().numpy()
            pooled = self.tap.pool_blocks(tok.shape[0])
        elif self.name == "signal-jepa":
            data, names = self._sjepa_signal(recording, cache_key, electrodes)
            n_win = int(round(duration * SJEPA_SFREQ))
            if abs(duration - round(duration)) > 1e-9 or n_win != int(round(duration)) * SJEPA_SFREQ:
                raise ValueError("Signal-JEPA windows must be a whole number of seconds")
            model, self.tap = self._sjepa_model(tuple(names), int(round(duration))); self.tap.clear()
            chunks = []
            for s_sec in starts:
                i0 = int(round(s_sec * SJEPA_SFREQ)); seg = data[:, i0 : i0 + n_win]
                if seg.shape[1] < n_win:
                    seg = np.pad(seg, ((0, 0), (0, n_win - seg.shape[1])))
                chunks.append(seg)
            xb = np.stack(chunks); self.n_flat += int((xb.std(axis=2) < 1e-7).any(axis=1).sum())
            x = torch.tensor(xb, dtype=torch.float32, device=self.device)
            feats = model(x, return_features=True)["features"]  # [B, tokens, 64]
            h_last = feats.mean(dim=1).float().cpu().numpy()
            pooled = self.tap.pool_blocks(x.shape[0])
        elif self.name == "cbramod":
            data, _ = self._cbramod_signal(recording, cache_key, electrodes)
            n_win = int(round(duration * CBRAMOD_SFREQ))
            if n_win % 200:
                raise ValueError(f"CBraMod reads 1 s (200 sample) patches: a {duration} s window is not a whole number of them")
            chunks = []
            for s_sec in starts:
                i0 = int(round(s_sec * CBRAMOD_SFREQ)); seg = data[:, i0 : i0 + n_win]
                if seg.shape[1] < n_win:
                    seg = np.pad(seg, ((0, 0), (0, n_win - seg.shape[1])))
                chunks.append(seg)
            xb = np.stack(chunks); self.n_flat += int((xb.std(axis=2) < 1e-7).any(axis=1).sum())
            x = torch.tensor(xb, dtype=torch.float32, device=self.device)
            feats = self.encoder(x, return_features=True)["features"]  # [B, C, patches, 200]
            h_last = feats.mean(dim=(1, 2)).float().cpu().numpy()
            pooled = self.tap.pool_blocks(x.shape[0])
        else:
            data, names = self._labram_signal(recording, cache_key, electrodes)
            n_win = int(round(duration * LABRAM_SFREQ))
            parts = max(1, int(np.ceil(duration / LABRAM_MAX_SEC)))
            sub = n_win // parts
            h_parts, layer_parts = [], []
            for p in range(parts):
                chunks = []
                for s_sec in starts:
                    i0 = int(round(s_sec * LABRAM_SFREQ)) + p * sub
                    seg = data[:, i0 : i0 + sub]
                    if seg.shape[1] < sub:
                        seg = np.pad(seg, ((0, 0), (0, sub - seg.shape[1])))
                    chunks.append(seg)
                x = torch.tensor(np.stack(chunks), dtype=torch.float32, device=self.device)
                self.tap.clear()
                out = self.encoder(x, ch_names=names, return_features=True)
                h_parts.append(out["embedding"].float().cpu().numpy())
                layer_parts.append(self.tap.pool_blocks(x.shape[0]))
            h_last = np.mean(h_parts, axis=0)
            pooled = [np.mean([lp[i] for lp in layer_parts], axis=0) for i in range(len(layer_parts[0]))]
        if len(pooled) != 3:
            raise RuntimeError(f"multi-layer hooks captured {len(pooled)} layers, need 3: refusing to fall back to the last layer silently")
        return h_last.astype(np.float32), np.stack(pooled, axis=1).astype(np.float32)


# ---- pacing: this runs next to other work on a shared machine --------------------------------------------------------------------------------------------------------
MAX_NEW_SHARDS: int | None = None  # set by --max-new: stop after this many new shards so the process exits and its GPU memory is returned (scripts/run_extraction.sh restarts it)
_NEW_SHARDS = 0
MIN_FREE_PERCENT = 12  # pause below this much free memory; swap use alone is not the signal (finished jobs leave stale swap behind)


def free_memory_percent() -> float:
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10).stdout
        return float(re.search(r"free percentage:\s*(\d+)%", out).group(1))
    except Exception:
        return 100.0


def wait_for_memory() -> None:
    """Pause between subjects while the machine is genuinely short of memory (under MIN_FREE_PERCENT free)."""
    while free_memory_percent() < MIN_FREE_PERCENT:
        print(f"[pause] {free_memory_percent():.0f}% memory free: waiting 60 s", flush=True)
        time.sleep(60)


def shard_done() -> bool:
    """Count a new shard; True once --max-new is reached. Frees GPU memory between shards."""
    global _NEW_SHARDS
    _NEW_SHARDS += 1
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return MAX_NEW_SHARDS is not None and _NEW_SHARDS >= MAX_NEW_SHARDS


def _save_shard(path: Path, parts: dict[str, list], subject: str, option_keys: list[str], emb: Embedder) -> bool:
    if not parts["y"]:
        return False
    np.savez_compressed(
        path,
        h_last=np.concatenate(parts["h_last"], axis=0),
        h_layers=np.concatenate(parts["h_layers"], axis=0),
        y=np.concatenate(parts["y"], axis=0),
        session_id=np.concatenate(parts["session"], axis=0),
        timestamp_sec=np.concatenate(parts["ts"], axis=0),
        subject_id=subject,
        option_keys=np.asarray(option_keys),
        encoder_id=emb.encoder_id,
        encoder_sha256=emb.sha,
    )
    flat = f", {emb.n_flat} windows with a constant channel (kept)" if getattr(emb, "n_flat", 0) else ""
    emb.n_flat = 0 if hasattr(emb, "n_flat") else 0
    print(f"[saved] {path} ({sum(len(a) for a in parts['y'])} windows{flat})", flush=True)
    return True


def _new_parts() -> dict[str, list]:
    return {"h_last": [], "h_layers": [], "y": [], "session": [], "ts": []}


def _write_manifest(target_dir: Path, dataset: str, emb: Embedder, hop_sec: float | None = None) -> None:
    meta = DATASET_META[dataset]
    # window_sec is the SCORING unit (hours of recorded stream = windows x window_sec): with an overlapping hop it is the hop, and the encoder's own window length is kept as model_window_sec
    manifest = {"dataset": dataset, "encoder": emb.name, "encoder_id": emb.encoder_id, "encoder_sha256": emb.sha, "option_keys": meta["option_keys"], "critical_classes": meta["critical_classes"], "window_sec": hop_sec or meta["window_sec"]}
    if hop_sec:
        manifest["model_window_sec"] = meta["window_sec"]
    (target_dir / "cohort_manifest.json").write_text(json.dumps(manifest, indent=2))


def extract_sleep_edf(encoder_name: str, out_dir: Path, *, max_subjects: int | None, device: str) -> None:
    """Sleep-EDF Expanded (sleep cassette) via MNE: Night 1 -> Night 2 per subject, 30 s AASM epochs in strict chronological order."""
    import mne
    from mne.datasets.sleep_physionet.age import fetch_data

    emb = Embedder(encoder_name, device)
    subject_ids = list(range(83))[: max_subjects or 83]  # the cassette study has subject ids 0..82; some lack a second night and are skipped below
    stage_map = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2, "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4}  # S3/S4 -> N3 (AASM)
    meta = DATASET_META["sleep-edf"]
    target_dir = out_dir / encoder_name / "sleep-edf"
    target_dir.mkdir(parents=True, exist_ok=True)
    for sid in subject_ids:
        shard_path = target_dir / f"sub-{sid:03d}.npz"
        if shard_path.exists():
            continue
        wait_for_memory()
        try:
            files = fetch_data(subjects=[sid], recording=[1, 2], on_missing="ignore")
        except Exception as exc:
            print(f"[warn] subject {sid}: fetch failed ({exc})"); continue
        if len(files) < 2:
            continue  # Night 1 -> Night 2 needs both nights
        parts = _new_parts()
        for night_idx, (psg_file, hyp_file) in enumerate(files):
            raw = mne.io.read_raw_edf(psg_file, preload=False, verbose="ERROR")
            raw.set_annotations(mne.read_annotations(hyp_file), emit_warning=False)
            events, _ = mne.events_from_annotations(raw, event_id=stage_map, chunk_duration=30.0, verbose="ERROR")
            if len(events) == 0:
                continue
            starts = events[:, 0] / float(raw.info["sfreq"])
            labels = events[:, 2].astype(np.int64)
            # the cassette recordings run about 22 h with the long daytime Wake before and after the night: crop to 30 min either side of the first and last sleep epoch (standard practice), so one night is about 8 h and N1 is not diluted
            asleep = np.where(labels != 0)[0]
            if len(asleep) == 0:
                continue
            keep = (starts >= starts[asleep[0]] - 1800.0) & (starts <= starts[asleep[-1]] + 1800.0)
            starts, labels = starts[keep], labels[keep]
            recording = psg_file  # a path for both encoders: the LaBraM cache is keyed on it
            for b0 in range(0, len(starts), 32):
                b_starts = starts[b0 : b0 + 32].tolist()
                h_last, h_layers = emb.embed(recording, b_starts, 30.0, cache_key=str(psg_file))
                parts["h_last"].append(h_last); parts["h_layers"].append(h_layers)
                parts["y"].append(labels[b0 : b0 + 32]); parts["session"].append(np.full(len(b_starts), night_idx, dtype=np.int64))
                parts["ts"].append(np.asarray(b_starts, dtype=np.float64) + night_idx * 100_000.0)  # night 2 strictly after night 1
        if _save_shard(shard_path, parts, f"sub-{sid:03d}", meta["option_keys"], emb) and shard_done():
            break
    emb.tap.close()
    _write_manifest(target_dir, "sleep-edf", emb)


# ---- CHB-MIT ---------------------------------------------------------------------------------------------------------------------------------------------------

_FILE_RE = re.compile(r"File Name:\s*(\S+\.edf)")
_START_RE = re.compile(r"File Start Time:\s*(\d+):(\d+):(\d+)")
_SZ_RE = re.compile(r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds\s*Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds", re.S)


def parse_chb_summary(text: str) -> list[dict[str, Any]]:
    """[{file, start_clock_sec|None, seizures:[(start_s, end_s)]}] in the order of the summary (= recording order). A few patients' summaries carry no clock times."""
    blocks = re.split(r"(?=File Name:)", text)
    out = []
    for b in blocks:
        m = _FILE_RE.search(b)
        if not m:
            continue
        st = _START_RE.search(b)
        clock = int(st.group(1)) * 3600 + int(st.group(2)) * 60 + int(st.group(3)) if st else None
        out.append({"file": m.group(1), "clock": clock, "seizures": [(int(a), int(c)) for a, c in _SZ_RE.findall(b)]})
    return out


def chb_timeline(entries: list[dict[str, Any]], durations: dict[str, float]) -> dict[str, float]:
    """Absolute start (seconds since the patient's first file) of each file, in recording order, NEVER overlapping the file before it. From the clock times when the summary has them: a clock that goes backwards, or a start that would land inside the previous file,
    means a day has passed, so the day counter advances until the file starts after the previous one ended (which also covers the 24:xx clock strings and the multi-day gaps some patients have; a gap longer than a day is understated, which only shortens the guard
    between files, never reorders them). Without clock times the files are taken as back to back. Raises if the order still cannot be made monotone."""
    t0: dict[str, float] = {}
    clocks = [e["clock"] for e in entries]
    if all(c is not None for c in clocks):
        base, day, prev_end = clocks[0], 0, -1.0
        for e in entries:
            dur = durations.get(e["file"], 3600.0)
            t = day * 86400 + e["clock"] - base
            guard = 0
            while t < prev_end:
                day += 1; guard += 1
                t = day * 86400 + e["clock"] - base
                if guard > 60:
                    raise ValueError(f"{e['file']}: cannot place the file after the previous one")
            t0[e["file"]] = float(t)
            prev_end = t + dur
        return t0
    acc = 0.0
    for e in entries:
        t0[e["file"]] = acc
        acc += durations.get(e["file"], 3600.0)
    return t0


def _chb_file(raw_dir: Path, pid: str, name: str) -> Path:
    """A CHB-MIT file from the local copy (aws s3 sync --no-sign-request s3://physionet-open/chbmit/1.0.0/ <raw-dir>, the PhysioNet open-data mirror: about 20x faster than physionet.org)."""
    for cand in (raw_dir / pid / name, raw_dir / pid / pid / name):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{name} not under {raw_dir / pid}: sync the CHB-MIT mirror first")


def extract_chb_mit(encoder_name: str, out_dir: Path, *, max_subjects: int | None, max_files: int | None, device: str, raw_dir: Path, patients: list[str] | None = None, hop_sec: float | None = None) -> None:
    """CHB-MIT scalp EEG: 8 s windows (non-overlapping, or every --hop-sec seconds), label 1 when the window overlaps a seizure interval; one shard per patient, files in recording order. ~42 GB for all 24 patients: use --max-subjects/--max-files for a local run."""
    import mne

    emb = Embedder(encoder_name, device)
    meta = DATASET_META["chb-mit"]
    target_dir = out_dir / encoder_name / "chb-mit"
    target_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    win = meta["window_sec"]
    hop = hop_sec or win
    pids = patients or [f"chb{k:02d}" for k in range(1, (max_subjects or 24) + 1)]
    for pid in pids:
        shard_path = target_dir / f"{pid}.npz"
        if shard_path.exists():
            continue
        wait_for_memory()
        summary = _chb_file(raw_dir, pid, f"{pid}-summary.txt")
        entries = parse_chb_summary(summary.read_text(errors="replace"))
        if max_files:
            entries = entries[:max_files]  # the earliest files, in recording order
        parts = _new_parts()
        durations: dict[str, float] = {}
        paths: dict[str, Path] = {}
        file_electrodes: list[set[str]] = []
        for e in entries:
            p = _chb_file(raw_dir, pid, e["file"])
            paths[e["file"]] = p
            hdr = mne.io.read_raw_edf(p, preload=False, verbose="ERROR")
            durations[e["file"]] = float(hdr.times[-1])
            file_electrodes.append({c for c in ((_bipolar(ch) if encoder_name in BIPOLAR_ENCODERS else _canonical(ch)) for ch in hdr.ch_names) if c is not None})
        # LaBraM sees the SAME electrodes in every file of a patient (the montage varies between files for some patients): the intersection over the patient's files
        electrodes = sorted(set.intersection(*file_electrodes)) if encoder_name in ("labram", *BIPOLAR_ENCODERS) and file_electrodes else None
        if encoder_name in ("labram", *BIPOLAR_ENCODERS) and not electrodes:
            print(f"[skip] {pid}: no {encoder_name} electrode is present in every file"); continue
        t0 = chb_timeline(entries, durations)
        for idx, e in enumerate(entries):
            dur = durations[e["file"]]
            starts = np.arange(0.0, dur - win + 1e-6, hop)
            if len(starts) == 0:
                continue
            labels = np.zeros(len(starts), dtype=np.int64)
            for a, b in e["seizures"]:
                labels[(starts < b) & (starts + win > a)] = 1  # any overlap with an annotated seizure
            recording: Any = str(paths[e["file"]])
            for b0 in range(0, len(starts), 32):
                bs = starts[b0 : b0 + 32].tolist()
                h_last, h_layers = emb.embed(recording, bs, win, cache_key=str(paths[e["file"]]), electrodes=electrodes)
                parts["h_last"].append(h_last); parts["h_layers"].append(h_layers)
                parts["y"].append(labels[b0 : b0 + 32]); parts["session"].append(np.full(len(bs), idx, dtype=np.int64))
                parts["ts"].append(np.asarray(bs, dtype=np.float64) + t0[e["file"]])
        if _save_shard(shard_path, parts, pid, meta["option_keys"], emb) and shard_done():
            break
    emb.tap.close()
    _write_manifest(target_dir, "chb-mit", emb, hop_sec)


# ---- Siena Scalp EEG (PhysioNet, open access; 14 adults, 512 Hz, referential 10-20, 47 seizures) -----------------------------------------------------------------

SIENA_PAIRS = ("FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ")
_SIENA_ALIAS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}  # the old 10-20 names Siena uses, mapped to the CHB-MIT pair names (T7 = T3, P7 = T5, T8 = T4, P8 = T6)
_SIENA_T = re.compile(r"(\d{1,2})\s*[.:]\s*(\d{2})\s*[.:]\s*(\d{2})")


def _siena_clock(text: str) -> int | None:
    m = _SIENA_T.search(text.replace(" ", "")) if text.strip().replace(" ", "")[:1].isdigit() else _SIENA_T.search(text)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) if m else None


def parse_siena_list(text: str, edf_names: set[str]) -> list[dict[str, Any]]:
    """[{file, clock, dur, seizures:[(start_s, end_s)] relative to the file start}] from a Siena `Seizures-list-PNxx.txt`. The lists are hand-typed: dots or colons in the clock times, a letter O for a zero in file names ('PNO6-1.edf'),
    several seizures in one file, a file name without the number, a trailing 'opure <time>' or '(CLINICAL ONSET)' note. The FIRST clock time on a line is taken (the clinical onset where two are given). Times are seconds after the file's registration start,
    wrapping over midnight. A seizure whose end is not after its start, falls outside the recording, or is longer than 600 s is a typing error: its end is set to start + 60 s (cohort median) and the event is flagged in the returned dict ('fixed')."""
    pid = re.search(r"(PN\d\d)", text.replace("PNO", "PN0")).group(1)
    parts = re.split(r"(?=Seizure n)", text)
    files: dict[str, dict[str, Any]] = {}
    cur: dict[str, Any] = {"fn": None, "rs": None, "re": None}
    for b in [parts[0]] + parts[1:]:
        def line(*keys: str) -> str | None:
            for ln in b.splitlines():
                if any(ln.strip().lower().startswith(k) for k in keys):
                    return ln.split(":", 1)[1] if ":" in ln else ln
            return None
        fn = line("file name")
        if fn:
            cur["fn"] = fn.strip().replace("PNO", "PN0")
        for k, keys in (("rs", ("registration start",)), ("re", ("registration end",))):
            v = _siena_clock(line(*keys) or "")
            if v is not None:
                cur[k] = v
        if b is parts[0]:
            continue
        ss, se = (_siena_clock(line(*k) or "") for k in (("seizure start", "start time"), ("seizure end", "end time")))
        fn = cur["fn"]
        if fn is None or fn not in edf_names:
            cands = [n for n in edf_names if n.startswith(pid)]
            fn = cands[0] if len(cands) == 1 else fn
        rs, re_ = cur["rs"], cur["re"]
        dur = (re_ - rs) % 86400
        s0, e0 = (ss - rs) % 86400, (se - rs) % 86400
        fixed = not (s0 < e0 <= dur and e0 - s0 <= 600)
        if fixed:
            e0 = s0 + 60
        f = files.setdefault(fn, {"file": fn, "clock": rs, "dur": float(dur), "seizures": [], "fixed": []})
        f["seizures"].append((float(s0), float(e0))); f["fixed"].append(fixed)
    return list(files.values())


def extract_siena(encoder_name: str, out_dir: Path, *, device: str, raw_dir: Path, patients: list[str] | None = None) -> None:
    """Siena Scalp EEG (aws s3 sync --no-sign-request s3://physionet-open/siena-scalp-eeg/1.0.0/ <raw-dir>): 8 s non-overlapping windows from each file's start, label 1 when the window overlaps an annotated seizure; one shard per patient, files in RECORDS order,
    absolute time from the registration clock (day wrap, as for CHB-MIT). The referential 10-20 recording is turned into the 18 standard longitudinal bipolar pairs CHB-MIT uses (SIENA_PAIRS); the old names T3/T4/T5/T6 are T7/T8/P7/P8, and the channel
    named '1' in the headers is O1 when O1 itself is absent. CBraMod only (the montage is the encoder's bipolar one). Encoder settings are NOT changed for this dataset."""
    import mne

    if encoder_name != "cbramod":
        raise SystemExit("Siena is wired for the CBraMod bipolar montage only")
    emb = Embedder(encoder_name, device); meta = DATASET_META["siena"]
    target_dir = out_dir / encoder_name / "siena"; target_dir.mkdir(parents=True, exist_ok=True)
    win = meta["window_sec"]
    names = [Path(x).name for x in (raw_dir / "RECORDS").read_text().split()]
    pids = patients or sorted({n[:4] for n in names})
    for pid in pids:
        shard_path = target_dir / f"{pid}.npz"
        if shard_path.exists():
            continue
        wait_for_memory()
        entries = parse_siena_list((raw_dir / pid / f"Seizures-list-{pid}.txt").read_text(errors="replace"), set(names))
        order = [n for n in names if n.startswith(pid)]
        entries = sorted(entries, key=lambda e: order.index(e["file"]))
        assert [e["file"] for e in entries] == order, (pid, [e["file"] for e in entries], order)
        durations = {e["file"]: float(mne.io.read_raw_edf(raw_dir / pid / e["file"], preload=False, verbose="ERROR").times[-1]) for e in entries}
        t0 = chb_timeline(entries, durations); parts = _new_parts()
        for idx, e in enumerate(entries):
            raw0 = mne.io.read_raw_edf(raw_dir / pid / e["file"], preload=False, verbose="ERROR"); sf = float(raw0.info["sfreq"]); dur = float(raw0.times[-1])
            canon = {}
            for ch in raw0.ch_names:
                c = ch.upper().replace("EEG", "").strip(" _-")
                canon[_SIENA_ALIAS.get(c, c)] = ch
            if "O1" not in canon and "1" in canon:
                canon["O1"] = canon["1"]
            need = sorted({x for pr in SIENA_PAIRS for x in pr.split("-")})
            missing = [x for x in need if x not in canon]
            if missing:
                raise ValueError(f"{e['file']}: electrodes {missing} not in {raw0.ch_names}")
            ix = {x: i for i, x in enumerate(need)}; picks = [canon[x] for x in need]
            starts = np.arange(0.0, dur - win + 1e-6, win)
            labels = np.zeros(len(starts), dtype=np.int64)
            for a_, b_ in e["seizures"]:
                labels[(starts < b_) & (starts + win > a_)] = 1
            # a long file (> 2 h; the 13-15 h overnight recordings) is embedded in 1 h segments (a whole number of windows) read with a 30 s margin on each side, so the zero-phase band-pass is unaffected at the cut points and memory stays bounded
            SEG, PAD = (3600.0, 30.0) if dur > 7200.0 else (dur + win, 0.0)
            for seg0 in np.arange(0.0, dur, SEG):
                in_seg = np.where((starts >= seg0 - 1e-6) & (starts < seg0 + SEG - 1e-6))[0]
                if len(in_seg) == 0:
                    continue
                r0 = max(0.0, seg0 - PAD); r1 = min(dur, starts[in_seg[-1]] + win + PAD)
                X = raw0.get_data(picks=picks, start=int(round(r0 * sf)), stop=int(round(r1 * sf)))
                bip = np.stack([X[ix[a_]] - X[ix[b_]] for a_, b_ in (pr.split("-") for pr in SIENA_PAIRS)])
                info = mne.create_info(list(SIENA_PAIRS), sf, "eeg"); rec = mne.io.RawArray(bip, info, verbose="ERROR"); del X, bip
                for b0 in range(0, len(in_seg), 32):
                    ii = in_seg[b0 : b0 + 32]; bs = (starts[ii] - r0).tolist()
                    h_last, h_layers = emb.embed(rec, bs, win, cache_key=f"{pid}/{e['file']}/{seg0:.0f}", electrodes=list(SIENA_PAIRS))
                    parts["h_last"].append(h_last); parts["h_layers"].append(h_layers)
                    parts["y"].append(labels[ii]); parts["session"].append(np.full(len(ii), idx, dtype=np.int64))
                    parts["ts"].append(starts[ii] + t0[e["file"]])
                emb._raw_cache = None; del rec
            print(f"[{pid}] {e['file']} {len(starts)} windows, {int(labels.sum())} seizure", flush=True)
        _save_shard(shard_path, parts, pid, meta["option_keys"], emb)
    emb.tap.close()
    _write_manifest(target_dir, "siena", emb, None)


def extract_helsinki(encoder_name: str, out_dir: Path, *, device: str, raw_dir: Path, patients: list[str] | None = None) -> None:
    """Helsinki neonatal EEG with seizure annotations (Zenodo 4940267, CC-BY-4.0): 79 recordings (eeg1..eeg79), 19 referential 10-20 channels at 256 Hz, three expert annotators with one 0/1 label per second (columns of annotations_2017_{A_fixed,B,C}.csv).
    Windows are 8 s and non-overlapping; per-second votes = sum of the three annotators, a second is seizure when votes >= 2 (majority), a window is 1 when any of its seconds is. Each shard also carries n_experts (the largest vote count in the window) and disagreement (1 when
    n_experts is 1 or 2). CBraMod takes the 18 longitudinal bipolar pairs of SIENA_PAIRS formed by subtraction (as for Siena); LaBraM takes the 19 referential electrodes (T3/T4/T5/T6 renamed T7/T8/P7/P8). A recording missing a required electrode is skipped and reported."""
    import mne

    if encoder_name not in ("cbramod", "labram"):
        raise SystemExit("Helsinki is wired for cbramod and labram")
    emb = Embedder(encoder_name, device); meta = DATASET_META["helsinki"]
    target_dir = out_dir / encoder_name / "helsinki"; target_dir.mkdir(parents=True, exist_ok=True)
    win = meta["window_sec"]
    votes = [np.genfromtxt(raw_dir / f, delimiter=",", skip_header=1) for f in ("annotations_2017_A_fixed.csv", "annotations_2017_B.csv", "annotations_2017_C.csv")]
    pids = patients or [f"eeg{k}" for k in range(1, 80)]
    ref19 = ["C3", "C4", "CZ", "F3", "F4", "F7", "F8", "FP1", "FP2", "FZ", "O1", "O2", "P3", "P4", "PZ", "T7", "T8", "P7", "P8"]
    for pid in pids:
        shard_path = target_dir / f"{pid}.npz"
        if shard_path.exists():
            continue
        wait_for_memory(); k = int(pid[3:]) - 1
        raw0 = mne.io.read_raw_edf(raw_dir / f"{pid}.edf", preload=True, verbose="ERROR"); sf = float(raw0.info["sfreq"]); dur = float(raw0.times[-1])
        canon = {}
        for ch in raw0.ch_names:
            c = ch.upper().replace("EEG", "").replace("-REF", "").strip(" _-")
            canon[_SIENA_ALIAS.get(c, c)] = ch
        missing = [x for x in ref19 if x not in canon]
        if missing:
            print(f"[skip] {pid}: electrodes {missing} missing from {raw0.ch_names}", flush=True); continue
        X = raw0.get_data(picks=[canon[x] for x in ref19]); ix = {x: i for i, x in enumerate(ref19)}; del raw0
        if encoder_name == "cbramod":
            data = np.stack([X[ix[a]] - X[ix[b]] for a, b in (pr.split("-") for pr in SIENA_PAIRS)]); names = list(SIENA_PAIRS)
        else:
            data, names = X, [x for x in ref19]
        rec = mne.io.RawArray(data, mne.create_info(names, sf, "eeg"), verbose="ERROR"); del X, data
        v = np.nansum([c[:, k] for c in votes], axis=0); nrow = int(np.sum(~np.isnan(votes[0][:, k])))
        starts = np.arange(0.0, dur - win + 1e-6, win)
        sec_votes = np.zeros(int(np.ceil(dur)) + 1)
        sec_votes[: min(len(v), len(sec_votes))] = v[: len(sec_votes)]
        ysec = (sec_votes >= 2)
        y = np.array([ysec[int(a) : int(a + win)].any() for a in starts], dtype=np.int64); nexp = np.array([sec_votes[int(a) : int(a + win)].max() for a in starts], dtype=np.int64)
        parts = _new_parts()
        for b0 in range(0, len(starts), 32):
            bs = starts[b0 : b0 + 32].tolist()
            h_last, h_layers = emb.embed(rec, bs, win, cache_key=f"helsinki/{pid}", electrodes=names if encoder_name == "cbramod" else [x for x in names])
            parts["h_last"].append(h_last); parts["h_layers"].append(h_layers)
            parts["y"].append(y[b0 : b0 + 32]); parts["session"].append(np.zeros(len(bs), dtype=np.int64)); parts["ts"].append(np.asarray(bs))
        _save_shard(shard_path, parts, pid, meta["option_keys"], emb)
        z = dict(np.load(shard_path)); z["n_experts"] = nexp; z["disagreement"] = ((nexp == 1) | (nexp == 2)).astype(np.int64); z["annot_rows"] = np.asarray(nrow); z["edf_seconds"] = np.asarray(dur)
        np.savez_compressed(shard_path, **z); emb._raw_cache = None
        print(f"[{pid}] {len(starts)} windows, {int(y.sum())} seizure, annotation rows {nrow} vs EDF {dur:.0f} s", flush=True)
    emb.tap.close()
    _write_manifest(target_dir, "helsinki", emb, None)


# ---- BCI Competition IV 2a ---------------------------------------------------------------------------------------------------------------------------------------

def extract_bcic_iv_2a(encoder_name: str, out_dir: Path, *, max_subjects: int | None, device: str) -> None:
    """BNCI2014_001 via moabb: 4 s motor-imagery epochs from the cue, session 1 (train) then session 2 (test), strict order within a session."""
    import mne
    from moabb.datasets import BNCI2014_001

    emb = Embedder(encoder_name, device)
    meta = DATASET_META["bcic-iv-2a"]
    target_dir = out_dir / encoder_name / "bcic-iv-2a"
    target_dir.mkdir(parents=True, exist_ok=True)
    ds = BNCI2014_001()
    cls = {"left_hand": 0, "right_hand": 1, "feet": 2, "tongue": 3}
    for sid in ds.subject_list[: max_subjects or 9]:
        shard_path = target_dir / f"sub-{sid:02d}.npz"
        if shard_path.exists():
            print(f"[skip] {shard_path}"); continue
        data = ds.get_data(subjects=[sid])[sid]
        parts = _new_parts()
        for sess_idx, sess_name in enumerate(sorted(data)):  # '0train' then '1test'
            t_off = 0.0
            for run_name in sorted(data[sess_name]):
                raw = data[sess_name][run_name]
                events, ev_id = mne.events_from_annotations(raw, event_id={k: v for k, v in raw.annotations.description.tolist() and {} or {}} or None, verbose="ERROR") if False else mne.events_from_annotations(raw, verbose="ERROR")
                inv = {v: k for k, v in ev_id.items()}
                rows = [(ev[0] / raw.info["sfreq"], cls[inv[ev[2]]]) for ev in events if inv.get(ev[2]) in cls]
                if not rows:
                    continue
                starts = [r[0] for r in rows]; labels = np.array([r[1] for r in rows], dtype=np.int64)
                eeg = raw.copy().pick("eeg")  # one copy per run, kept alive for the whole run; its cache key is explicit, never its id()
                key = f"bcic-{sid}-{sess_name}-{run_name}"
                for b0 in range(0, len(starts), 32):
                    bs = starts[b0 : b0 + 32]
                    h_last, h_layers = emb.embed(eeg, bs, 4.0, cache_key=key)
                    parts["h_last"].append(h_last); parts["h_layers"].append(h_layers)
                    parts["y"].append(labels[b0 : b0 + 32]); parts["session"].append(np.full(len(bs), sess_idx, dtype=np.int64))
                    parts["ts"].append(np.asarray(bs, dtype=np.float64) + t_off + sess_idx * 100_000.0)
                t_off += float(raw.times[-1]) + 60.0
        if _save_shard(shard_path, parts, f"sub-{sid:02d}", meta["option_keys"], emb) and shard_done():
            break
    emb.tap.close()
    _write_manifest(target_dir, "bcic-iv-2a", emb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen EEG foundation embeddings.")
    parser.add_argument("--encoder", choices=["universal-brain", "labram", "cbramod", "signal-jepa"], required=True)
    parser.add_argument("--dataset", choices=["chb-mit", "sleep-edf", "bcic-iv-2a", "siena", "helsinki"], required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/chbmit"), help="local copy of CHB-MIT (about 42 GB): aws s3 sync --no-sign-request s3://physionet-open/chbmit/1.0.0/ <dir>")
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--patients", default=None, help="CHB-MIT: comma-separated patient ids (e.g. chb04,chb05) so two machines can split the cohort; shards are per patient, so the halves just merge")
    parser.add_argument("--max-new", type=int, default=None, help="stop after this many NEW shards, so the process exits and returns its GPU memory; run it in a loop (scripts/run_extraction.sh)")
    parser.add_argument("--hop-sec", type=float, default=None, help="CHB-MIT: hop between 8 s windows (default: non-overlapping). The manifest's window_sec becomes the hop so false alarms per hour stay in recorded hours")
    parser.add_argument("--max-files", type=int, default=None, help="CHB-MIT: cap the files per patient (earliest first) for a local run")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args = parser.parse_args()
    global MAX_NEW_SHARDS
    MAX_NEW_SHARDS = args.max_new
    if args.dataset == "sleep-edf":
        extract_sleep_edf(args.encoder, args.out_dir, max_subjects=args.max_subjects, device=args.device)
    elif args.dataset == "helsinki":
        extract_helsinki(args.encoder, args.out_dir, device=args.device, raw_dir=args.raw_dir, patients=[x.strip() for x in args.patients.split(",")] if args.patients else None)
    elif args.dataset == "siena":
        extract_siena(args.encoder, args.out_dir, device=args.device, raw_dir=args.raw_dir, patients=[x.strip() for x in args.patients.split(",")] if args.patients else None)
    elif args.dataset == "chb-mit":
        extract_chb_mit(args.encoder, args.out_dir, max_subjects=args.max_subjects, max_files=args.max_files, device=args.device, raw_dir=args.raw_dir, patients=[x.strip() for x in args.patients.split(",")] if args.patients else None, hop_sec=args.hop_sec)
    else:
        extract_bcic_iv_2a(args.encoder, args.out_dir, max_subjects=args.max_subjects, device=args.device)


if __name__ == "__main__":
    main()
