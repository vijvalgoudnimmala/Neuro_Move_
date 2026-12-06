"""Unified inference engine for MiniRocket+Ridge, FBCSP+LDA, and 5-Finger CNN+Transformer."""
from pathlib import Path
import re
import time
import joblib
import numpy as np
import torch

from backend.benchmarks import get_subject_benchmark
from backend.config import (
    CLASS_NAMES,
    CLASSES_5F,
    CNN_TRANSFORMER_MODELS_DIR,
    FBCSP_MODELS_DIR,
    MINIROCKET_MODELS_DIR,
    MOTOR_CHANNELS,
    PROCESSED_DIR,
    TARGET_SFREQ,
)
from backend.preprocessing import (
    preprocess_edf_fbcsp,
    preprocess_edf_minirocket,
    preprocess_mat_5finger,
)
from src.cnn_transformer_5f import EEGCNNTransformer
from src.physionet_fbcsp_lda import compute_filter_bank, euclidean_align


def list_available_models() -> dict:
    mr = sorted([p.name for p in MINIROCKET_MODELS_DIR.glob("S*.joblib")]) if MINIROCKET_MODELS_DIR.exists() else []
    fb = sorted([p.name for p in FBCSP_MODELS_DIR.glob("*.joblib")]) if FBCSP_MODELS_DIR.exists() else []
    ct = sorted([p.name for p in CNN_TRANSFORMER_MODELS_DIR.glob("*.pt")]) if CNN_TRANSFORMER_MODELS_DIR.exists() else []
    return {
        "minirocket": mr,
        "fbcsp_lda": fb,
        "cnn_transformer_5f": ct,
        "total_count": len(mr) + len(fb) + len(ct),
    }


def resolve_minirocket_path(filename: str | None) -> Path:
    available = sorted(MINIROCKET_MODELS_DIR.glob("S*.joblib")) if MINIROCKET_MODELS_DIR.exists() else []
    if not available:
        raise FileNotFoundError(f"No MiniRocket models found in {MINIROCKET_MODELS_DIR}.")
    sub_match = re.search(r"(S\d{3})", filename or "", re.IGNORECASE)
    if sub_match:
        candidate = MINIROCKET_MODELS_DIR / f"{sub_match.group(1).upper()}.joblib"
        if candidate.exists():
            return candidate
    return available[0]


def resolve_fbcsp_path(filename: str | None) -> Path:
    available = sorted(FBCSP_MODELS_DIR.glob("*.joblib")) if FBCSP_MODELS_DIR.exists() else []
    if not available:
        raise FileNotFoundError(f"No FBCSP+LDA models found in {FBCSP_MODELS_DIR}.")
    sub_match = re.search(r"(S\d{3})", filename or "", re.IGNORECASE)
    if sub_match:
        candidate = FBCSP_MODELS_DIR / f"{sub_match.group(1).upper()}_fbcsp_lda.joblib"
        if candidate.exists():
            return candidate
    global_path = FBCSP_MODELS_DIR / "GLOBAL_fbcsp_lda.joblib"
    return global_path if global_path.exists() else available[0]


def resolve_5f_path(filename: str | None) -> Path:
    if not CNN_TRANSFORMER_MODELS_DIR.exists():
        raise FileNotFoundError(f"5-Finger models dir missing: {CNN_TRANSFORMER_MODELS_DIR}")
    stem = Path(filename or "").stem
    subj_pt = CNN_TRANSFORMER_MODELS_DIR / f"{stem}.pt"
    if subj_pt.exists():
        return subj_pt
    fallback = CNN_TRANSFORMER_MODELS_DIR / "cnn_transformer_5f.pt"
    if fallback.exists():
        return fallback
    pts = sorted(CNN_TRANSFORMER_MODELS_DIR.glob("*.pt"))
    if not pts:
        raise FileNotFoundError(f"No 5-Finger .pt weights found in {CNN_TRANSFORMER_MODELS_DIR}")
    return pts[0]


def _softmax(scores: np.ndarray, temperature: float = 0.22) -> np.ndarray:
    scaled = scores / temperature
    shifted = scaled - np.max(scaled)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)


def _summarize_overall(out_trials: list[dict], class_labels: list[str]) -> dict | None:
    if not out_trials:
        return None
    class_counts = {name: 0 for name in class_labels}
    prob_sum = np.zeros(len(class_labels), dtype=np.float64)
    for t in out_trials:
        class_counts[t["predicted_class"]] += 1
        for i, c in enumerate(class_labels):
            prob_sum[i] += t["probabilities"][c]

    mean_probs = prob_sum / len(out_trials)
    overall_name = max(class_labels, key=lambda c: (class_counts[c], float(mean_probs[class_labels.index(c)])))
    dom_trials = [t for t in out_trials if t["predicted_class"] == overall_name]
    dom_probs = {
        c: round(float(np.mean([t["probabilities"][c] for t in dom_trials])), 4)
        for c in class_labels
    }
    return {
        "predicted_class": overall_name,
        "confidence_pct": round(float(dom_probs[overall_name] * 100.0), 2),
        "probabilities": dom_probs,
        "class_counts": class_counts,
    }


def _build_eeg_preview(sig_21ch: np.ndarray) -> dict:
    """Build 7-channel waveform preview + 21-channel RMS map from a (21, T) segment."""
    rms = np.sqrt(np.mean(sig_21ch ** 2, axis=1))
    return {
        "C3": [round(float(v), 2) for v in sig_21ch[8, ::2]],
        "Cz": [round(float(v), 2) for v in sig_21ch[10, ::2]],
        "C4": [round(float(v), 2) for v in sig_21ch[12, ::2]],
        "Fc3": [round(float(v), 2) for v in sig_21ch[1, ::2]],
        "Fc4": [round(float(v), 2) for v in sig_21ch[5, ::2]],
        "Cp3": [round(float(v), 2) for v in sig_21ch[15, ::2]],
        "Cp4": [round(float(v), 2) for v in sig_21ch[19, ::2]],
        "channel_rms": {MOTOR_CHANNELS[i]: round(float(rms[i]), 2) for i in range(len(MOTOR_CHANNELS))},
    }


def predict_edf_minirocket(edf_path: Path, display_name: str) -> dict:
    model_path = resolve_minirocket_path(display_name)
    run_match = re.search(r"R(\d+)", display_name or "", re.IGNORECASE)
    run_num = int(run_match.group(1)) if run_match else None

    t_pre0 = time.perf_counter()
    trials = preprocess_edf_minirocket(edf_path, run_num)
    preprocess_sec = round(time.perf_counter() - t_pre0, 2)

    subject_code = model_path.stem.upper()
    subject_bench = get_subject_benchmark(subject_code)

    if not trials:
        return {
            "mode": "minirocket",
            "file_type": "edf",
            "branch": "4-Class MiniRocket + Ridge (Basepaper)",
            "filename": display_name,
            "model_used": model_path.name,
            "subject_detected": subject_code,
            "subject_benchmarks": subject_bench,
            "total_trials": 0,
            "accuracy_pct": None,
            "latency_ms_per_sample": 0.0,
            "preprocess_sec": preprocess_sec,
            "overall_result": None,
            "trials": [],
            "message": "No T1/T2 motor imagery trials found in this EDF.",
        }

    bundle = joblib.load(model_path)
    minirocket, scaler, ridge = bundle["minirocket"], bundle["scaler"], bundle["ridge"]

    all_windows = np.concatenate([t["windows"] for t in trials], axis=0)
    t_inf0 = time.perf_counter()
    feats = minirocket.transform(all_windows)
    feats_s = scaler.transform(feats)
    scores = ridge.decision_function(feats_s)
    latency_ms = round((time.perf_counter() - t_inf0) * 1000.0 / len(all_windows), 2)

    classes = [int(c) for c in ridge.classes_]
    out_trials = []
    correct, total_known = 0, 0
    ptr = 0

    for t in trials:
        n_w = len(t["windows"])
        avg_score = scores[ptr:ptr + n_w].mean(axis=0)
        ptr += n_w

        ordered_scores = np.zeros(len(CLASS_NAMES), dtype=np.float64)
        for pos, cls_id in enumerate(classes):
            ordered_scores[cls_id] = float(avg_score[pos])

        probs = _softmax(ordered_scores)
        pred_idx = int(np.argmax(ordered_scores))
        pred_name = CLASS_NAMES[pred_idx]

        if t["true_class"] != "Unknown":
            total_known += 1
            if pred_name == t["true_class"]:
                correct += 1

        out_trials.append({
            "trial_index": t["trial_index"],
            "onset_sec": t["onset_sec"],
            "true_class": t["true_class"],
            "predicted_class": pred_name,
            "confidence_pct": round(float(np.max(probs) * 100.0), 1),
            "probabilities": {CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(CLASS_NAMES))},
            "eeg_preview": _build_eeg_preview(t["windows"][0][:21]),
        })

    return {
        "mode": "minirocket",
        "file_type": "edf",
        "branch": "4-Class MiniRocket + Ridge (Basepaper)",
        "filename": display_name,
        "model_used": model_path.name,
        "subject_detected": subject_code,
        "subject_benchmarks": subject_bench,
        "total_trials": len(out_trials),
        "accuracy_pct": round(correct / total_known * 100.0, 1) if total_known > 0 else None,
        "latency_ms_per_sample": latency_ms,
        "preprocess_sec": preprocess_sec,
        "overall_result": _summarize_overall(out_trials, CLASS_NAMES),
        "trials": out_trials,
    }


def predict_edf_fbcsp(edf_path: Path, display_name: str) -> dict:
    model_path = resolve_fbcsp_path(display_name)
    subj_match = re.search(r"(S\d{3})", display_name or "", re.IGNORECASE)
    subject_code = subj_match.group(1).upper() if subj_match else model_path.stem.split("_")[0].upper()
    subject_bench = get_subject_benchmark(subject_code)

    t_pre0 = time.perf_counter()
    X, y_true, onsets = preprocess_edf_fbcsp(edf_path, display_name)
    preprocess_sec = round(time.perf_counter() - t_pre0, 2)

    if len(X) == 0:
        return {
            "mode": "fbcsp_lda",
            "file_type": "edf",
            "branch": "4-Class FBCSP + Shrinkage LDA (Novelty)",
            "filename": display_name,
            "model_used": model_path.name,
            "subject_detected": subject_code,
            "subject_benchmarks": subject_bench,
            "total_trials": 0,
            "accuracy_pct": None,
            "latency_ms_per_sample": 0.0,
            "preprocess_sec": preprocess_sec,
            "overall_result": None,
            "trials": [],
            "message": "Rest-baseline recording (R01/R02) has no T1/T2 movement trials. Upload R03–R14.",
        }

    bundle = joblib.load(model_path)
    X_in = euclidean_align(X) if bundle.get("ea") else X
    X_bands = compute_filter_bank(X_in)

    t_inf0 = time.perf_counter()
    feats = np.hstack([csp.transform(xb) for csp, xb in zip(bundle["csps"], X_bands)])
    feats = bundle["scaler"].transform(bundle["selector"].transform(feats))
    probs = bundle["lda"].predict_proba(feats)
    preds = probs.argmax(axis=1)
    latency_ms = round(((time.perf_counter() - t_inf0) * 1000.0) / len(X), 2)

    out_trials = []
    correct, labeled = 0, 0
    for idx, (p_idx, yt, on) in enumerate(zip(preds, y_true, onsets), 1):
        true_lbl = CLASS_NAMES[yt] if yt >= 0 else "Unknown"
        pred_lbl = CLASS_NAMES[int(p_idx)]
        if yt >= 0:
            labeled += 1
            if int(p_idx) == yt:
                correct += 1
        seg_uv = X[idx - 1] * 1e6
        seg_uv = seg_uv - seg_uv.mean(axis=1, keepdims=True)
        out_trials.append({
            "trial_index": idx,
            "onset_sec": on,
            "true_class": true_lbl,
            "predicted_class": pred_lbl,
            "confidence_pct": round(float(probs[idx - 1, p_idx] * 100.0), 1),
            "probabilities": {CLASS_NAMES[i]: round(float(probs[idx - 1, i]), 4) for i in range(len(CLASS_NAMES))},
            "eeg_preview": _build_eeg_preview(seg_uv),
        })

    return {
        "mode": "fbcsp_lda",
        "file_type": "edf",
        "branch": "4-Class FBCSP + Shrinkage LDA (Novelty)",
        "filename": display_name,
        "model_used": model_path.name,
        "subject_detected": subject_code,
        "subject_benchmarks": subject_bench,
        "total_trials": len(out_trials),
        "accuracy_pct": round((correct / labeled) * 100.0, 1) if labeled else None,
        "latency_ms_per_sample": latency_ms,
        "preprocess_sec": preprocess_sec,
        "overall_result": _summarize_overall(out_trials, CLASS_NAMES),
        "trials": out_trials,
    }


def predict_edf_compare(edf_path: Path, display_name: str) -> dict:
    mr = predict_edf_minirocket(edf_path, display_name)
    fb = predict_edf_fbcsp(edf_path, display_name)

    mr_trials = mr.get("trials", [])
    fb_trials = fb.get("trials", [])
    n_pair = min(len(mr_trials), len(fb_trials))
    agree = sum(
        1 for i in range(n_pair) if mr_trials[i]["predicted_class"] == fb_trials[i]["predicted_class"]
    )
    agreement_pct = round((agree / n_pair) * 100.0, 1) if n_pair > 0 else None

    primary = fb if (fb.get("accuracy_pct") or 0) >= (mr.get("accuracy_pct") or 0) else mr
    return {
        "mode": "compare",
        "file_type": "edf",
        "branch": "4-Class Dual-Model Comparison (MiniRocket+Ridge vs FBCSP+LDA)",
        "filename": display_name,
        "model_used": f"{mr['model_used']} vs {fb['model_used']}",
        "subject_detected": mr.get("subject_detected"),
        "subject_benchmarks": fb.get("subject_benchmarks") or mr.get("subject_benchmarks"),
        "total_trials": primary.get("total_trials", 0),
        "accuracy_pct": primary.get("accuracy_pct"),
        "latency_ms_per_sample": primary.get("latency_ms_per_sample", 0.0),
        "preprocess_sec": round((mr.get("preprocess_sec", 0) + fb.get("preprocess_sec", 0)), 2),
        "agreement_pct": agreement_pct,
        "overall_result": primary.get("overall_result"),
        "trials": primary.get("trials", []),
        "minirocket": mr,
        "fbcsp_lda": fb,
    }


def predict_mat_5finger(mat_path: Path, display_name: str) -> dict:
    pt_path = resolve_5f_path(display_name)
    t_pre0 = time.perf_counter()
    X, y_true, onsets = preprocess_mat_5finger(mat_path)
    preprocess_sec = round(time.perf_counter() - t_pre0, 2)

    if len(X) == 0:
        return {
            "mode": "5finger",
            "file_type": "mat",
            "branch": "5-Finger CNN + Transformer (Novelty)",
            "filename": display_name,
            "model_used": pt_path.name,
            "subject_detected": Path(display_name).stem,
            "total_trials": 0,
            "accuracy_pct": None,
            "latency_ms_per_sample": 0.0,
            "preprocess_sec": preprocess_sec,
            "overall_result": None,
            "trials": [],
            "message": "No 5-finger trials (markers 1–5) found in this .mat file.",
        }

    model = EEGCNNTransformer(n_channels=X.shape[1], n_classes=5)
    model.load_state_dict(torch.load(pt_path, map_location="cpu"))
    model.eval()

    t_inf0 = time.perf_counter()
    with torch.no_grad():
        logits = model(torch.from_numpy(X))
        probs = torch.softmax(logits, dim=1).numpy()
    preds = probs.argmax(axis=1)
    latency_ms = round(((time.perf_counter() - t_inf0) * 1000.0) / len(X), 2)

    out_trials = []
    correct = 0
    for idx, (p_idx, yt, on) in enumerate(zip(preds, y_true, onsets), 1):
        if int(p_idx) == int(yt):
            correct += 1
        out_trials.append({
            "trial_index": idx,
            "onset_sec": on,
            "true_class": CLASSES_5F[int(yt)],
            "predicted_class": CLASSES_5F[int(p_idx)],
            "confidence_pct": round(float(probs[idx - 1, p_idx] * 100.0), 1),
            "probabilities": {CLASSES_5F[i]: round(float(probs[idx - 1, i]), 4) for i in range(len(CLASSES_5F))},
            "eeg_preview": _build_eeg_preview(X[idx - 1] * 10.0),
        })

    return {
        "mode": "5finger",
        "file_type": "mat",
        "branch": "5-Finger CNN + Transformer (Novelty)",
        "filename": display_name,
        "model_used": pt_path.name,
        "subject_detected": Path(display_name).stem,
        "total_trials": len(out_trials),
        "accuracy_pct": round((correct / len(out_trials)) * 100.0, 1),
        "latency_ms_per_sample": latency_ms,
        "preprocess_sec": preprocess_sec,
        "overall_result": _summarize_overall(out_trials, CLASSES_5F),
        "trials": out_trials,
    }


def extract_real_eeg_showcase(subject_code: str = "S072") -> dict:
    """Extract real preprocessed mu/beta EEG signals and 21-CH RMS amplitudes for all 4 classes."""
    clean_code = subject_code.upper()
    npz_path = PROCESSED_DIR / f"{clean_code}.npz"
    if not npz_path.exists():
        available = sorted(PROCESSED_DIR.glob("S*.npz"))
        if not available:
            raise FileNotFoundError(f"No processed .npz files found in {PROCESSED_DIR}.")
        npz_path = available[0]
        clean_code = npz_path.stem.upper()

    with np.load(npz_path) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)
        trial_ids = data["trial_ids"].astype(np.int64)

    key_channels = [("Fc3", 1), ("Fc4", 5), ("C3", 8), ("Cz", 10), ("C4", 12), ("Cp3", 15), ("Cp4", 19)]
    n_samples = X.shape[2]
    time_sec = [round(i / TARGET_SFREQ, 3) for i in range(0, n_samples, 2)]

    classes_out = {}
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        idx_matches = np.where(y == cls_idx)[0]
        if len(idx_matches) == 0:
            continue
        win = X[idx_matches[0]]
        tid = int(trial_ids[idx_matches[0]])
        mu_rms = np.sqrt(np.mean(win[:21] ** 2, axis=1))
        beta_rms = np.sqrt(np.mean(win[21:] ** 2, axis=1))

        classes_out[cls_name] = {
            "trial_id": tid,
            "mu": {name: [round(float(v), 2) for v in win[ch_i, ::2]] for name, ch_i in key_channels},
            "beta": {name: [round(float(v), 2) for v in win[21 + ch_i, ::2]] for name, ch_i in key_channels},
            "channel_rms_mu": {MOTOR_CHANNELS[i]: round(float(mu_rms[i]), 2) for i in range(len(MOTOR_CHANNELS))},
            "channel_rms_beta": {MOTOR_CHANNELS[i]: round(float(beta_rms[i]), 2) for i in range(len(MOTOR_CHANNELS))},
        }

    available_subjects = sorted([p.stem.upper() for p in PROCESSED_DIR.glob("S*.npz")])
    return {
        "subject": clean_code,
        "available_subjects": available_subjects,
        "sfreq_hz": TARGET_SFREQ,
        "time_sec": time_sec,
        "channels": MOTOR_CHANNELS,
        "classes": classes_out,
    }
