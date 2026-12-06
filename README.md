# NeuroMove Combined — Unified Basepaper & Novelty MI-EEG BCI

A single unified FastAPI + Bioluminescent Lab prototype combining:
1. **Basepaper (PhysioNet 4-Class `.edf`)**:
   - **MiniRocket + RidgeClassifierCV** (10 subject models in `models/minirocket/`)
   - **CNN-LSTM Regularized** (benchmarked on identical 80/20 trial splits)
2. **Novelty (4-Class `.edf` + 5-Finger `.mat`)**:
   - **9-Band FBCSP + Shrinkage LDA/SVC Ensemble** (Euclidean-aligned, `models/fbcsp_lda/`)
   - **Multi-Scale CNN + 2-Layer Transformer + 5-Shift TTA** for 5-finger Kaya 2018 `.mat` decoding (`models/cnn_transformer_5f/`)

## Run the Unified Prototype
```powershell
cd "C:\Users\Vijval Goud\Downloads\neuromove_combined"
python -m backend.main
```
Open http://127.0.0.1:8000 in your browser.
