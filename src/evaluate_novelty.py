"""Generates combined Milestone-3 Novelty summary chart from saved JSON reports."""
import json
import matplotlib.pyplot as plt
import numpy as np

from src.config import REPORTS_DIR


def generate_summary_chart():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for fname in ["fbcsp_lda_results.json", "cnn_transformer_5f_results.json"]:
        p = REPORTS_DIR / fname
        if p.exists():
            records.append(json.loads(p.read_text(encoding="utf-8")))

    if not records:
        print("No JSON reports found in reports/ yet.")
        return

    labels = [
        "4-Class FBCSP +\nShrinkage LDA/SVC" if "FBCSP" in r["branch"] else "5-Finger CNN +\nTransformer (Kaya 5F)"
        for r in records
    ]
    train_vals = [r["mean_train_acc"] * 100 for r in records]
    test_vals = [r["mean_test_acc"] * 100 for r in records]

    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=180)
    b1 = ax.bar(x - w / 2, train_vals, w, label="Train Accuracy (%)", color="#1E3A5F")
    b2 = ax.bar(x + w / 2, test_vals, w, label="Test Accuracy (%)", color="#0284C7")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.2f}%", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    out = REPORTS_DIR / "novelty_summary.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    print(f"Saved chart: {out}")