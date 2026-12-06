"""Branch 1 (Multi-Scale Inception CNN + Transformer + 5-Shift TTA): 5-Finger Kaya 2018."""
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from src.config import KAYA_5F_DIR, MODELS_DIR, REPORTS_DIR
from src.kaya_5f_loader import extract_single_kaya_mat


class EEGCNNTransformer(nn.Module):
    """Multi-Scale Conv1d (k=7,15,31) + 2-Layer TransformerEncoder for 5-finger EEG."""

    def __init__(self, n_channels: int = 21, n_classes: int = 5, d_model: int = 72, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        b_ch = d_model // 3  # 24 per scale -> 72 total
        self.b1 = nn.Conv1d(n_channels, b_ch, kernel_size=7, padding=3, bias=False)
        self.b2 = nn.Conv1d(n_channels, b_ch, kernel_size=15, padding=7, bias=False)
        self.b3 = nn.Conv1d(n_channels, b_ch, kernel_size=31, padding=15, bias=False)
        self.conv_stem = nn.Sequential(
            nn.BatchNorm1d(d_model),
            nn.ELU(),
            nn.AvgPool1d(4),
            nn.Dropout(0.25),
            nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model, bias=False),
            nn.Conv1d(d_model, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.ELU(),
            nn.AvgPool1d(2),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 128, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.25, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(0.3),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x):
        z = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
        z = self.conv_stem(z).transpose(1, 2)
        z = z + self.pos_emb[:, : z.size(1), :]
        z = self.transformer(z).mean(dim=1)
        return self.head(z)


def _augment_batch(xb: torch.Tensor) -> torch.Tensor:
    noise = torch.randn_like(xb) * 0.025
    shift = int(torch.randint(-3, 4, (1,)).item())
    return torch.roll(xb + noise, shifts=shift, dims=-1)


def _predict_tta(model, X_np: np.ndarray, device) -> np.ndarray:
    x_t = torch.from_numpy(X_np).to(device)
    probs = sum(torch.softmax(model(torch.roll(x_t, shifts=s, dims=-1)), dim=1) for s in (-4, -2, 0, 2, 4)) / 5.0
    return probs.cpu().numpy().argmax(1)


def _train_fold(X_tr, y_tr, X_te, y_te, epochs: int = 26, batch_size: int = 64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EEGCNNTransformer(n_channels=X_tr.shape[1], n_classes=5).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    dl = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=batch_size, shuffle=True)

    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = _augment_batch(xb).to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        tr_acc = accuracy_score(y_tr, model(torch.from_numpy(X_tr).to(device)).cpu().numpy().argmax(1))
        t0 = time.perf_counter()
        te_preds = _predict_tta(model, X_te, device)
        lat_ms = ((time.perf_counter() - t0) * 1000.0) / len(X_te)
    return model, tr_acc, accuracy_score(y_te, te_preds), f1_score(y_te, te_preds, average="macro"), lat_ms


def train_and_eval_5f_cnn_transformer():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = MODELS_DIR / "cnn_transformer_5f"
    out_dir.mkdir(parents=True, exist_ok=True)

    mat_files = sorted(KAYA_5F_DIR.glob("*.mat"))
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found in {KAYA_5F_DIR}")

    results, best_global_model, best_global_acc = [], None, -1.0
    for mat_path in mat_files:
        X, y, _ = extract_single_kaya_mat(mat_path)
        if len(y) < 50:
            continue
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        tr_accs, te_accs, f1s, lats = [], [], [], []
        best_subj_model, best_subj_acc = None, -1.0

        for tr_idx, te_idx in skf.split(X, y):
            m, tr_a, te_a, f1, lat = _train_fold(X[tr_idx], y[tr_idx], X[te_idx], y[te_idx])
            tr_accs.append(tr_a); te_accs.append(te_a); f1s.append(f1); lats.append(lat)
            if te_a > best_subj_acc:
                best_subj_acc, best_subj_model = te_a, m

        if best_subj_model is not None:
            torch.save(best_subj_model.state_dict(), out_dir / f"{mat_path.stem}.pt")
            if best_subj_acc > best_global_acc:
                best_global_acc, best_global_model = best_subj_acc, best_subj_model

        row = {
            "subject_file": mat_path.name,
            "n_trials": int(len(y)),
            "train_acc": float(np.mean(tr_accs)),
            "test_acc": float(np.mean(te_accs)),
            "macro_f1": float(np.mean(f1s)),
            "latency_ms": float(np.mean(lats)),
        }
        results.append(row)
        print(f"{mat_path.name} | Train: {row['train_acc']*100:.2f}% | Test: {row['test_acc']*100:.2f}% | F1: {row['macro_f1']:.4f}", flush=True)

    if best_global_model is not None:
        torch.save(best_global_model.state_dict(), out_dir / "cnn_transformer_5f.pt")

    summary = {
        "branch": "5-Finger Multi-Scale CNN + Transformer (Kaya 2018)",
        "split_mode": "5-Fold Per-Subject Trial CV",
        "mean_train_acc": float(np.mean([r["train_acc"] for r in results])),
        "mean_test_acc": float(np.mean([r["test_acc"] for r in results])),
        "mean_macro_f1": float(np.mean([r["macro_f1"] for r in results])),
        "mean_latency_ms": float(np.mean([r["latency_ms"] for r in results])),
        "subjects": results,
    }
    (REPORTS_DIR / "cnn_transformer_5f_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary