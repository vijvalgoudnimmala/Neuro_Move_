"""Branch 2: 4-Class 9-Band FBCSP + Shrinkage LDA/SVC + Euclidean-Aligned Global Fallback."""
import json
import time
from pathlib import Path

import joblib
import mne
import numpy as np
from mne.decoding import CSP
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.stats import kurtosis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import VotingClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import (
    EVENT_TO_4CLASS,
    MODELS_DIR,
    MOTOR_CHANNELS,
    PHYSIONET_DIR,
    REPORTS_DIR,
    RUNS_4CLASS,
    SUBJECTS_4CLASS,
    SUBWINDOW_OFFSETS,
    TARGET_SFREQ_4CLASS,
    WINDOW_SEC_4CLASS,
)

mne.set_log_level("WARNING")

FBCSP_BANDS_9 = [
    (4.0, 8.0), (6.0, 10.0), (8.0, 12.0),
    (10.0, 14.0), (12.0, 16.0), (16.0, 20.0),
    (20.0, 24.0), (24.0, 28.0), (28.0, 32.0),
]
CSP_COMPONENTS = 6


def euclidean_align(X: np.ndarray) -> np.ndarray:
    """Unsupervised covariance alignment per recording/subject (zero label leakage)."""
    if len(X) < 2:
        return X
    covs = np.einsum("nct,ndt->ncd", X, X) / float(X.shape[-1])
    R_bar = np.mean(covs, axis=0) + 1e-6 * np.eye(X.shape[1], dtype=np.float64)
    vals, vecs = np.linalg.eigh(R_bar)
    vals = np.maximum(vals, 1e-8)
    R_inv_sqrt = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    return np.einsum("cd,ndt->nct", R_inv_sqrt, X)


def _clean_motor_signal(edf_path: Path):
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
    ch_map = {c.rstrip(".").lower(): c for c in raw.ch_names}
    picks = [ch_map[m.lower()] for m in MOTOR_CHANNELS if m.lower() in ch_map]
    if len(picks) < 18:
        raise ValueError(f"Expected motor channels missing in {edf_path.name}")

    orig_sfreq = float(raw.info["sfreq"])
    raw.pick(picks)
    raw.set_eeg_reference("average", projection=False, verbose=False)

    data = raw.get_data()
    if int(round(orig_sfreq)) != TARGET_SFREQ_4CLASS:
        data = resample_poly(data, TARGET_SFREQ_4CLASS, int(round(orig_sfreq)), axis=1)

    info = mne.create_info(ch_names=picks, sfreq=TARGET_SFREQ_4CLASS, ch_types="eeg")
    raw_128 = mne.io.RawArray(data, info, verbose=False)
    raw_hp = raw_128.copy().filter(1.0, 40.0, method="iir", verbose=False)
    ica = mne.preprocessing.ICA(
        n_components=min(10, len(picks)),
        method="fastica",
        random_state=42,
        max_iter=300,
        fit_params={"tol": 1e-2},
        verbose=False,
    )
    ica.fit(raw_hp)
    sources = ica.get_sources(raw_hp).get_data()
    bad_idx = [i for i, s in enumerate(sources) if abs(float(kurtosis(s))) > 4.0]
    if bad_idx:
        ica.exclude = bad_idx[:3]
        raw_128 = ica.apply(raw_128, verbose=False)

    events, event_id = mne.events_from_annotations(raw, verbose=False)
    return raw_128.get_data(), orig_sfreq, events, event_id


def load_subject_4class(subj_id: int):
    X_list, y_list, trial_ids = [], [], []
    n_samples = int(WINDOW_SEC_4CLASS * TARGET_SFREQ_4CLASS)
    trial_counter = 0

    for run in RUNS_4CLASS:
        edf_path = PHYSIONET_DIR / f"S{subj_id:03d}" / f"S{subj_id:03d}R{run:02d}.edf"
        if not edf_path.exists():
            continue
        data, orig_sfreq, events, event_id = _clean_motor_signal(edf_path)
        id_to_name = {v: k for k, v in event_id.items()}
        scale = TARGET_SFREQ_4CLASS / orig_sfreq

        for ev in events:
            ev_name = id_to_name.get(int(ev[2]), "")
            if (run, ev_name) not in EVENT_TO_4CLASS:
                continue
            cls = EVENT_TO_4CLASS[(run, ev_name)]
            onset = int(round(ev[0] * scale))
            added = False
            for off in SUBWINDOW_OFFSETS:
                s0 = onset + int(round(off * TARGET_SFREQ_4CLASS))
                s1 = s0 + n_samples
                if s1 <= data.shape[1]:
                    X_list.append(data[:, s0:s1])
                    y_list.append(cls)
                    trial_ids.append(trial_counter)
                    added = True
            if added:
                trial_counter += 1

    if not X_list:
        raise FileNotFoundError(f"No 4-class trials found for S{subj_id:03d} in {PHYSIONET_DIR}")
    return np.asarray(X_list, dtype=np.float64), np.asarray(y_list, dtype=np.int64), np.asarray(trial_ids, dtype=np.int64)


def compute_filter_bank(X: np.ndarray, sfreq: int = TARGET_SFREQ_4CLASS):
    nyq = 0.5 * sfreq
    bands_out = []
    for lo, hi in FBCSP_BANDS_9:
        sos = butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        bands_out.append(sosfiltfilt(sos, X, axis=-1))
    return bands_out


def _make_classifier():
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    svc = SVC(C=2.0, kernel="rbf", gamma="scale", probability=True, random_state=42)
    return VotingClassifier(estimators=[("lda", lda), ("svc", svc)], voting="soft", weights=[2, 1])


def train_and_eval_fbcsp_lda():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = MODELS_DIR / "fbcsp_lda"
    out_dir.mkdir(parents=True, exist_ok=True)

    subject_results = []
    global_X, global_y = [], []

    for subj in SUBJECTS_4CLASS:
        try:
            X, y, trial_ids = load_subject_4class(subj)
        except FileNotFoundError as exc:
            print(f"[SKIP] {exc}")
            continue

        global_X.append(euclidean_align(X))
        global_y.append(y)

        X_bands = compute_filter_bank(X)
        cv = StratifiedGroupKFold(n_splits=5)
        train_accs, test_accs, f1s, aucs, latencies = [], [], [], [], []

        for tr_idx, te_idx in cv.split(X, y, groups=trial_ids):
            y_tr, y_te = y[tr_idx], y[te_idx]

            tr_feats, te_feats = [], []
            for xb in X_bands:
                csp = CSP(n_components=CSP_COMPONENTS, reg="ledoit_wolf", log=True, norm_trace=False)
                tr_feats.append(csp.fit_transform(xb[tr_idx], y_tr))
                te_feats.append(csp.transform(xb[te_idx]))

            F_tr = np.hstack(tr_feats)
            F_te = np.hstack(te_feats)

            k_best = min(28, F_tr.shape[1])
            selector = SelectKBest(mutual_info_classif, k=k_best)
            F_tr_sel = selector.fit_transform(F_tr, y_tr)
            F_te_sel = selector.transform(F_te)

            scaler = StandardScaler()
            F_tr_sc = scaler.fit_transform(F_tr_sel)
            F_te_sc = scaler.transform(F_te_sel)

            clf = _make_classifier()
            clf.fit(F_tr_sc, y_tr)

            t0 = time.perf_counter()
            preds_te = clf.predict(F_te_sc)
            probs_te = clf.predict_proba(F_te_sc)
            latencies.append(((time.perf_counter() - t0) * 1000.0) / len(te_idx))

            train_accs.append(accuracy_score(y_tr, clf.predict(F_tr_sc)))
            test_accs.append(accuracy_score(y_te, preds_te))
            f1s.append(f1_score(y_te, preds_te, average="macro"))
            try:
                aucs.append(roc_auc_score(y_te, probs_te, multi_class="ovr", average="macro"))
            except ValueError:
                pass

        final_csps, full_feats = [], []
        for xb in X_bands:
            csp = CSP(n_components=CSP_COMPONENTS, reg="ledoit_wolf", log=True, norm_trace=False)
            full_feats.append(csp.fit_transform(xb, y))
            final_csps.append(csp)
        F_full = np.hstack(full_feats)
        selector = SelectKBest(mutual_info_classif, k=min(28, F_full.shape[1])).fit(F_full, y)
        scaler = StandardScaler().fit(selector.transform(F_full))
        clf = _make_classifier().fit(scaler.transform(selector.transform(F_full)), y)
        joblib.dump({"csps": final_csps, "selector": selector, "scaler": scaler, "lda": clf}, out_dir / f"S{subj:03d}_fbcsp_lda.joblib")

        res = {
            "subject": f"S{subj:03d}",
            "n_windows": int(len(y)),
            "train_acc": float(np.mean(train_accs)),
            "test_acc": float(np.mean(test_accs)),
            "macro_f1": float(np.mean(f1s)),
            "macro_auc": float(np.mean(aucs)) if aucs else None,
            "latency_ms": float(np.mean(latencies)),
        }
        subject_results.append(res)
        print(f"S{subj:03d} | Train: {res['train_acc']*100:.2f}% | Test: {res['test_acc']*100:.2f}% | F1: {res['macro_f1']:.4f}", flush=True)

    # Train Euclidean-Aligned GLOBAL fallback model for any unseen subject (S001, S003, etc.)
    if global_X:
        X_g = np.concatenate(global_X, axis=0)
        y_g = np.concatenate(global_y, axis=0)
        Xg_bands = compute_filter_bank(X_g)
        g_csps, g_feats = [], []
        for xb in Xg_bands:
            csp = CSP(n_components=CSP_COMPONENTS, reg="ledoit_wolf", log=True, norm_trace=False)
            g_feats.append(csp.fit_transform(xb, y_g))
            g_csps.append(csp)
        F_g = np.hstack(g_feats)
        sel_g = SelectKBest(mutual_info_classif, k=min(28, F_g.shape[1])).fit(F_g, y_g)
        sc_g = StandardScaler().fit(sel_g.transform(F_g))
        clf_g = _make_classifier().fit(sc_g.transform(sel_g.transform(F_g)), y_g)
        joblib.dump({"csps": g_csps, "selector": sel_g, "scaler": sc_g, "lda": clf_g, "ea": True}, out_dir / "GLOBAL_fbcsp_lda.joblib")
        print("Saved GLOBAL_fbcsp_lda.joblib (Euclidean-Aligned fallback for unseen subjects)", flush=True)

    summary = {
        "branch": "4-Class 9-Band FBCSP + Shrinkage LDA/SVC Ensemble (PhysioNet)",
        "mean_train_acc": float(np.mean([r["train_acc"] for r in subject_results])) if subject_results else 0.0,
        "mean_test_acc": float(np.mean([r["test_acc"] for r in subject_results])) if subject_results else 0.0,
        "mean_macro_f1": float(np.mean([r["macro_f1"] for r in subject_results])) if subject_results else 0.0,
        "mean_latency_ms": float(np.mean([r["latency_ms"] for r in subject_results])) if subject_results else 0.0,
        "subjects": subject_results,
    }
    (REPORTS_DIR / "fbcsp_lda_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary