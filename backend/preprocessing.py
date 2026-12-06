"""Unified EEG preprocessing for 4-class PhysioNet (.edf) and 5-finger Kaya (.mat)."""
from pathlib import Path
import re
import numpy as np
import mne
from mne.preprocessing import ICA

from backend.config import (
    CLASS_NAMES,
    EVENT_TO_CLASS,
    MOTOR_CHANNELS,
    N_SAMPLES,
    SUBWINDOW_OFFSETS,
    TARGET_SFREQ,
)
from src.kaya_5f_loader import extract_single_kaya_mat
from src.physionet_fbcsp_lda import _clean_motor_signal


def normalize_channel_name(name: str) -> str:
    return name.replace(".", "").strip().lower()


def find_motor_channels(raw: mne.io.BaseRaw):
    normalized = {normalize_channel_name(ch): ch for ch in raw.ch_names}
    selected = []
    for desired in MOTOR_CHANNELS:
        key = desired.lower()
        if key not in normalized:
            raise RuntimeError(f"Channel '{desired}' not found in EDF.")
        selected.append(normalized[key])
    return selected


def apply_ica_and_split_bands(raw: mne.io.BaseRaw, fast_inference: bool = False):
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    raw.pick(find_motor_channels(raw))
    if fast_inference and raw.info["sfreq"] != TARGET_SFREQ:
        raw.resample(TARGET_SFREQ, npad="auto", verbose="ERROR")

    raw_for_ica = raw.copy().filter(l_freq=1.0, h_freq=40.0, verbose="ERROR")
    ica = ICA(
        n_components=15,
        method="fastica",
        fit_params={"tol": 0.05 if fast_inference else 1e-3},
        max_iter=50 if fast_inference else 1000,
        random_state=42,
        verbose="ERROR",
    )
    ica.fit(raw_for_ica, verbose="ERROR")

    sources = ica.get_sources(raw_for_ica).get_data()
    kurt = np.mean(
        ((sources - sources.mean(axis=1, keepdims=True)) / (sources.std(axis=1, keepdims=True) + 1e-8)) ** 4,
        axis=1,
    )
    bad_idx = np.where(kurt > 10.0)[0].tolist()
    if len(bad_idx) < 12:
        ica.exclude = bad_idx

    raw_clean = ica.apply(raw.copy(), verbose="ERROR")
    raw_mu = raw_clean.copy().filter(l_freq=8.0, h_freq=14.0, fir_design="firwin", verbose="ERROR")
    if raw_mu.info["sfreq"] != TARGET_SFREQ:
        raw_mu.resample(TARGET_SFREQ, npad="auto", verbose="ERROR")
    raw_beta = raw_clean.copy().filter(l_freq=14.0, h_freq=30.0, fir_design="firwin", verbose="ERROR")
    if raw_beta.info["sfreq"] != TARGET_SFREQ:
        raw_beta.resample(TARGET_SFREQ, npad="auto", verbose="ERROR")
    return raw_mu, raw_beta


def preprocess_edf_minirocket(edf_path: Path, run_num: int | None):
    raw_mu, raw_beta = apply_ica_and_split_bands(
        mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR"),
        fast_inference=True,
    )
    events, event_id = mne.events_from_annotations(raw_mu, verbose="ERROR")
    inv_id = {v: k for k, v in event_id.items()}

    trials = []
    for sample, _, code in events:
        ann = inv_id.get(code)
        if ann not in ("T1", "T2"):
            continue
        windows, valid = [], True
        for off in SUBWINDOW_OFFSETS:
            start = sample + int(off * TARGET_SFREQ)
            stop = start + N_SAMPLES
            if stop > raw_mu.n_times:
                valid = False
                break
            s_mu = raw_mu.get_data(start=start, stop=stop) * 1e6
            s_beta = raw_beta.get_data(start=start, stop=stop) * 1e6
            sig = np.concatenate([s_mu, s_beta], axis=0)
            sig = sig - sig.mean(axis=1, keepdims=True)
            windows.append(sig.astype(np.float32))
        if valid and windows:
            true_label = EVENT_TO_CLASS.get((run_num, ann)) if run_num else None
            trials.append({
                "trial_index": len(trials) + 1,
                "onset_sec": round(sample / TARGET_SFREQ, 2),
                "true_class": CLASS_NAMES[true_label] if true_label is not None else "Unknown",
                "windows": np.stack(windows, axis=0),
            })
    return trials


def preprocess_edf_fbcsp(edf_path: Path, filename: str):
    m = re.search(r"R(\d{2})", filename or "", re.IGNORECASE)
    run_num = int(m.group(1)) if m else None
    data, orig_sfreq, events, event_id = _clean_motor_signal(edf_path)
    id_to_name = {v: k for k, v in event_id.items()}
    scale = TARGET_SFREQ / orig_sfreq

    X_list, y_true, onsets = [], [], []
    for ev in events:
        ev_name = id_to_name.get(int(ev[2]), "")
        if ev_name not in ("T1", "T2"):
            continue
        if run_num is not None and (run_num, ev_name) in EVENT_TO_CLASS:
            cls = EVENT_TO_CLASS[(run_num, ev_name)]
        elif run_num in (1, 2):
            continue
        else:
            cls = -1

        onset = int(round(ev[0] * scale))
        s0 = onset + int(round(SUBWINDOW_OFFSETS[0] * TARGET_SFREQ))
        s1 = s0 + N_SAMPLES
        if s1 <= data.shape[1]:
            X_list.append(data[:, s0:s1])
            y_true.append(cls)
            onsets.append(round(float(ev[0] / orig_sfreq), 2))

    if not X_list:
        return np.empty((0, 21, N_SAMPLES), dtype=np.float64), [], []
    return np.asarray(X_list, dtype=np.float64), y_true, onsets


def preprocess_mat_5finger(mat_path: Path):
    return extract_single_kaya_mat(mat_path)
