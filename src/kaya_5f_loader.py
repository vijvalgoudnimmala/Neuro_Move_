"""Branch 1 Data Loader: Kaya 2018 5F (.mat) 21-CH (1-40 Hz, 0.0-1.0s)."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt

from src.config import KAYA_5F_DIR, KAYA_TARGET_SFREQ, KAYA_TRIAL_SEC


def _extract_kaya_struct(mat_path: Path):
    mat = loadmat(str(mat_path), struct_as_record=False, squeeze_me=True)
    if "o" not in mat:
        raise KeyError(f"Expected struct 'o' in {mat_path.name}; found {list(mat.keys())}")
    o = mat["o"]
    data = np.asarray(o.data, dtype=np.float32)
    marker = np.asarray(o.marker, dtype=np.int64).ravel()
    sfreq = int(round(float(getattr(o, "sampFreq", 200))))
    return data, marker, sfreq


def extract_single_kaya_mat(mat_path: Path):
    data, marker, orig_sfreq = _extract_kaya_struct(mat_path)
    data = data[:, :21].T  # 21 EEG channels (exclude X3 sync)
    data = data - np.mean(data, axis=1, keepdims=True)

    nyq_orig = 0.5 * orig_sfreq
    sos = butter(4, [1.0 / nyq_orig, min(40.0, nyq_orig - 1.0) / nyq_orig], btype="bandpass", output="sos")
    data = sosfiltfilt(sos, data, axis=1)
    data = data - np.mean(data, axis=0, keepdims=True)  # CAR

    if orig_sfreq != KAYA_TARGET_SFREQ:
        data = resample_poly(data, KAYA_TARGET_SFREQ, orig_sfreq, axis=1)
        scale = KAYA_TARGET_SFREQ / orig_sfreq
    else:
        scale = 1.0

    n_samples = int(KAYA_TRIAL_SEC * KAYA_TARGET_SFREQ)
    prev = np.concatenate([[0], marker[:-1]])
    onsets = np.where((marker >= 1) & (marker <= 5) & (marker != prev))[0]

    X_list, y_list, onset_secs = [], [], []
    for on in onsets:
        cls = int(marker[on]) - 1
        s0 = int(round(on * scale))
        s1 = s0 + n_samples
        if s1 <= data.shape[1]:
            seg = data[:, s0:s1]
            mu = seg.mean(axis=1, keepdims=True)
            sd = seg.std(axis=1, keepdims=True) + 1e-6
            X_list.append((seg - mu) / sd)
            y_list.append(cls)
            onset_secs.append(round(float(on / orig_sfreq), 2))

    if not X_list:
        return np.empty((0, 21, n_samples), dtype=np.float32), np.empty((0,), dtype=np.int64), []

    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list, dtype=np.int64), onset_secs


def load_kaya_5f_dataset(data_dir: Path = KAYA_5F_DIR):
    mat_files = sorted(data_dir.glob("*.mat"))
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found in {data_dir}. Check KAYA_5F_DIR.")

    X_all, y_all, subj_all = [], [], []
    for s_idx, mat_path in enumerate(mat_files):
        X_s, y_s, _ = extract_single_kaya_mat(mat_path)
        if len(y_s) == 0:
            continue
        X_all.append(X_s)
        y_all.append(y_s)
        subj_all.append(np.full(len(y_s), s_idx, dtype=np.int64))

    if not X_all:
        raise ValueError(f"No 5-finger trials (markers 1..5) extracted from {data_dir}")

    return np.concatenate(X_all, axis=0), np.concatenate(y_all, axis=0), np.concatenate(subj_all, axis=0)