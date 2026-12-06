# PROJECT SCHOOL REPORT

**ON**

## “NeuroMove: Unified Dual-Branch Motor Imagery EEG Brain–Computer Interface (4-Class Limb & 5-Finger Decoding)”

**Bachelor of Technology in Computer Science and Engineering**

**By**
- **Vijval Goud** — `[Hall Ticket Number]`
- **Manaswini** — `[Hall Ticket Number]`
- **Priyanka** — `[Hall Ticket Number]`
- **Meghana** — `[Hall Ticket Number]`
- **Shushank** — `[Hall Ticket Number]`

**Under the Guidance of**
**Dr. Shilpa Mam**, Project Mentor

**Keshav Memorial College of Engineering (KMCE)**
*(Sponsored by Keshav Memorial Educational Society (KMES), Approved by AICTE, New Delhi & Affiliated to JNTUH, Hyderabad)*
Koheda Road, Chintapalliguda(V), Ibrahimpatnam(M), R.R Dist – 501510
Email: `principal@kmce.in` | Website: `www.kmce.in`
**Academic Year: 2026–2027** | **Project ID: G1437**

---

## CERTIFICATE

**DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING**
**Keshav Memorial College of Engineering**

This is to certify that the Project School work entitled **“NeuroMove: Unified Dual-Branch Motor Imagery EEG Brain–Computer Interface (4-Class Limb & 5-Finger Decoding)”**, carried out by **Vijval Goud, Manaswini, Priyanka, Meghana, and Shushank** (`[Hall Ticket Numbers]`), is a bonafide work completed under the Project School Programme during the academic year **2026–2027**, as part of the **Bachelor of Technology (B.Tech.) in Computer Science and Engineering**.

This work has been carried out under the guidance and supervision of the concerned faculty members.

**PROJECT MENTOR**
Dr. Shilpa Mam

---

## ABSTRACT

Motor Imagery Electroencephalography (MI-EEG) enables non-invasive Brain–Computer Interfaces (BCIs) by decoding imagined limb and finger movements directly from sensorimotor cortical rhythms ($\mu$: 8–14 Hz and $\beta$: 14–30 Hz). However, conventional MI-EEG pipelines suffer from three critical limitations: (1) overlapping window leakage during cross-validation that inflates offline accuracy, (2) high-latency preprocessing when running full-rank Independent Component Analysis (ICA) at native sampling rates, and (3) fragmentation between coarse 4-class limb decoding and fine-grained 5-finger somatotopy.

**NeuroMove (Project ID: G1437)** addresses these challenges through a **unified, leakage-free dual-branch BCI web platform** combining our **Basepaper** and **Novelty** architectures into a single 3-tier FastAPI application:
1. **Basepaper Branch (PhysioNet EEGMMIDB, 10 Subjects, 900 Trials, 4 Classes — Left Fist, Right Fist, Both Fists, Both Feet):** Benchmarks **MiniRocket (1,000 kernels) + RidgeClassifierCV** (**86.67%** 80/20 held-out test accuracy, **81.89%** 10-fold CV at **1.34 ms/sample**) against a **Regularized CNN-LSTM** baseline (**68.33%** test accuracy at **8.89 ms/sample**).
2. **Novelty Branch 1 (PhysioNet 4-Class `.edf`):** Introduces **Euclidean Alignment + 9-Band Filter Bank Common Spatial Patterns (FBCSP, 4–32 Hz) + Shrinkage LDA/SVC Ensemble**, achieving **82.50%** mean trial-grouped CV accuracy (peak **97.22%** on Subject `S029`) at **0.16 ms/sample** CPU latency.
3. **Novelty Branch 2 (Kaya et al. 2018 5-Finger `.mat`):** Introduces a **Multi-Scale Inception Conv1d + 2-Layer Transformer Encoder with 5-Shift Test-Time Augmentation (TTA)** to decode **Thumb, Index, Middle, Ring, and Pinkie**, achieving **50.76%** mean 5-fold CV accuracy across 19 sessions (2.54$\times$ above the 20% random-chance baseline, peaking at **68.50%** on `5F-SubjectE-160415`) at **2.05 ms/sample**.

All 41 trained model weights (`.joblib` and `.pt`) are served through a unified FastAPI backend and an interactive Bioluminescent Lab frontend featuring side-by-side `.edf` model comparison, auto-routed `.mat` 5-finger decoding, paginated trial inspection, and a live graphical Brain Stimulation & Motor Execution Demo.

---

## CHAPTER 1: INTRODUCTION

### 1.1 Project Overview
Brain–Computer Interfaces (BCIs) translate neural activity into actionable digital commands without requiring peripheral muscle movement, offering transformative potential for neuro-rehabilitation, assistive prosthetics, and hands-free human–computer interaction. Among non-invasive modalities, Motor Imagery Electroencephalography (MI-EEG) is widely adopted because imagining movement produces measurable Event-Related Desynchronization (ERD) and Synchronization (ERS) in the sensorimotor $\mu$ (8–14 Hz) and $\beta$ (14–30 Hz) frequency bands over the primary motor cortex (M1) and supplementary motor area (SMA).

The **NeuroMove** project unifies two complementary research stages—our **Basepaper** study and our **Novelty** architecture—into one cohesive, real-time web application:
- **Basepaper (PhysioNet EEGMMIDB, `.edf`):** Evaluates 10 subjects (`S002`, `S004`, `S007`, `S029`, `S034`, `S042`, `S062`, `S072`, `S085`, `S094`) across 4 motor imagery classes (*Left Fist, Right Fist, Both Fists, Both Feet*) using **MiniRocket + RidgeClassifierCV** and **CNN-LSTM**.
- **Novelty (`.edf` + Kaya 2018 `.mat`):** Extends 4-class decoding with **Euclidean-Aligned 9-Band FBCSP + Shrinkage LDA**, and introduces **5-Finger Somatotopy** (*Thumb, Index, Middle, Ring, Pinkie*) from `.mat` recordings using a **Multi-Scale Inception CNN + Transformer**.

### 1.2 Problem Statement
Existing MI-EEG research prototypes face four major barriers to real-world deployment:
1. **Data Leakage in Evaluation:** Sliding-window segmentation before train/test splitting leaks temporally correlated subwindows of the same trial across folds, overstating generalization.
2. **High Preprocessing Latency:** Applying FastICA at 160 Hz+ across all 64 channels is computationally expensive for live CPU inference.
3. **Coarse Command Space:** Standard PhysioNet pipelines only distinguish 4 gross limb classes and cannot decode fine individual finger movements.
4. **Fragmented Tooling:** Basepaper models, novelty models, and visualizations often live in separate offline scripts rather than a single interactive prototype.

### 1.3 Objectives
- **Objective 1:** Implement strict, leakage-free trial-grouped preprocessing and evaluation across both PhysioNet (`.edf`) and Kaya 2018 (`.mat`) datasets.
- **Objective 2:** Benchmark **MiniRocket + Ridge** and **CNN-LSTM** (Basepaper) against **9-Band FBCSP + Shrinkage LDA** (Novelty) on identical 4-class motor imagery tasks.
- **Objective 3:** Design and train a **Multi-Scale CNN + Transformer** pipeline for 5-finger `.mat` decoding (*Thumb, Index, Middle, Ring, Pinkie*).
- **Objective 4:** Unify all 41 trained models into a single **3-tier FastAPI + Web UI** supporting side-by-side `.edf` comparison, auto-routed `.mat` inference, paginated trial tables, 4-model benchmark visualization, and a live graphical Brain Stimulation & Motor Execution Demo.

---

## CHAPTER 2: SYSTEM ARCHITECTURE

### 2.1 3-Tier Architecture Diagram

![NeuroMove 3-Tier System Architecture](C:/Users/Vijval%20Goud/.gemini/antigravity/brain/2d56594c-23d5-4c74-b33e-bd982db2bf21/architecture_3tier.png)

```mermaid
flowchart TB
    subgraph T1["Tier 1: Presentation Layer (HTML5 / CSS3 / Vanilla JS / Canvas & SVG)"]
        UI1["Hero & 360° Interactive Brain"]
        UI2["Dual-Branch Decoder (.EDF Compare & .MAT 5-Finger)"]
        UI3["4-Model Benchmark Studio"]
        UI4["03/04 Live Brain Stimulation & Motor Execution Demo"]
    end

    subgraph T2["Tier 2: Application & ML Inference Layer (FastAPI + Uvicorn + MNE + PyTorch + Aeon)"]
        API["FastAPI REST Gateway (/api/predict, /api/benchmarks, /api/models)"]
        PRE["Preprocessing: CAR, 21-CH Motor Pick, 128Hz FastICA, Bandpass"]
        M4["4-Class Engines: MiniRocket+Ridge & 9-Band FBCSP+LDA"]
        M5["5-Finger Engine: Multi-Scale CNN + 2-Layer Transformer"]
    end

    subgraph T3["Tier 3: Data, Weights & Persistence Layer (Local File System)"]
        D1["Raw Datasets: PhysioNet .EDF & Kaya .MAT"]
        D2["Model Weights: 10x MiniRocket .joblib, 11x FBCSP .joblib, 20x CNN+Trans .pt"]
        D3["Benchmark Reports: fbcsp_lda_results.json & cnn_transformer_5f_results.json"]
    end

    T1 <-->|HTTP / JSON / Multipart FormData| T2
    T2 <-->|Disk I/O via Joblib, Torch, SciPy, MNE| T3
```

### 2.2 Explanation of the Architecture
NeuroMove follows a clean **3-Tier Architecture** separating user interaction, signal processing/ML inference, and model/data persistence:

1. **Tier 1 — Presentation Layer (Frontend):**
   Built with semantic HTML5, custom CSS3 (`styles.css`), and modular Vanilla JavaScript (`app.js`), this tier renders an interactive **360° 3D Brain** in the hero section, a **4-mode Dual-Branch Decoder** (`Compare Both`, `MiniRocket + Ridge`, `FBCSP + Shrinkage LDA`, and `5-Finger CNN + Transformer`), a **paginated trial-by-trial table** (25 trials/page), a **4-Model Benchmark Studio**, and the **Live Brain Stimulation & Motor Execution Demo** (`#explore`) with animated cortical hotspots and graphical Left Hand, Right Hand, Both Hands, Both Feet, and 5-Finger indicators.
2. **Tier 2 — Application & ML Inference Layer (Backend):**
   Powered by **FastAPI** and **Uvicorn** (`backend/main.py`), this tier exposes REST endpoints for health checks, benchmark retrieval, and EEG file inference. Incoming `.edf` files are routed to `predict_edf_compare()`, `predict_edf_minirocket()`, or `predict_edf_fbcsp()` (`backend/inference.py`), while `.mat` files auto-route to `predict_mat_5finger()`. Preprocessing (`backend/preprocessing.py`) performs Common Average Referencing (CAR), 21-channel motor cortex selection, 128 Hz resampling, FastICA artifact suppression, and band-pass filtering.
3. **Tier 3 — Data, Weights & Persistence Layer:**
   Stores all **41 pre-trained model artifacts** (`models/minirocket/*.joblib`, `models/fbcsp_lda/*.joblib`, `models/cnn_transformer_5f/*.pt`), preprocessed `.npz` signals (`data/processed/`), and verified JSON evaluation reports (`reports/fbcsp_lda_results.json`, `reports/cnn_transformer_5f_results.json`).

---

## CHAPTER 3: FRONTEND IMPLEMENTATION

### 3.1 Technologies Used
- **HTML5 & CSS3:** Responsive grid/bento layout, sticky-header bounded trial tables (`max-height: 390px`), and a high-contrast Bioluminescent Lab palette (`#222f30` abyssal ink, `#cef79e` bioluminescent lime, `#f8f9f6` bone white).
- **Vanilla JavaScript (ES6+):** Asynchronous `fetch()` API integration, dynamic DOM rendering, 25-row table pagination (`trialsPage`), and `requestAnimationFrame` animations.
- **HTML5 Canvas 2D & Inline SVG:** Powers the 360° rotatable/zoomable brain model, multi-channel $\mu$-band EEG waveform plots (`C3`, `Cz`, `C4`, `Fc3`, `Fc4`), and the live motor cortex + limb stimulation graphics.

### 3.2 Frontend Design and Implementation
1. **Hero & 4-Model KPIs (`#hero`):** Displays headline test accuracies across all 4 models (**86.67%** MiniRocket, **82.50%** FBCSP+LDA, **68.33%** CNN-LSTM, **50.76%** 5-Finger CNN+Transformer) alongside an interactive 360° brain canvas.
2. **Unified Dual-Branch Decoder (`#decoder`):**
   - **4-Mode Branch Selector:** Users can choose `Compare Both (.EDF: MiniRocket vs FBCSP+LDA)`, `MiniRocket + Ridge (.EDF)`, `FBCSP + Shrinkage LDA (.EDF)`, or `5-Finger CNN + Transformer (.MAT)`. Selecting a `.mat` file automatically highlights the 5-Finger mode.
   - **Results & Side-by-Side Comparison:** Renders overall predicted class, confidence %, normalized probability bars (4-class or 5-finger), latency/preprocessing metrics, and a side-by-side comparison card showing MiniRocket vs. FBCSP+LDA accuracy, latency, and trial agreement %.
   - **Paginated Trial Table & Waveform Viewer:** Displays 25 trials per page with `Prev`/`Next` controls. Clicking any trial row plots its extracted EEG waveform and triggers that trial in the Live Stimulation Demo.
3. **4-Model Benchmark Studio (`#comparison`):** Interactive tabs (`80/20: MiniRocket vs CNN-LSTM`, `Novelty: FBCSP + LDA`, `Novelty: CNN + Transformer`, `10-Fold CV`, and `All 4 Models Matrix`) displaying per-subject bars, confusion matrices, and latency tables.
4. **Live Brain Stimulation & Motor Execution Demo (`#explore`):** Streams through decoded trials (or an interactive 9-action demo sequence) at 1.5s intervals with Play/Pause/Prev/Next controls, illuminating contralateral/bilateral cortical electrodes (`C3`, `C4`, `Cz`, `Fc3`, `Fc4`, `Fcz`) and animating graphical **Left Hand, Right Hand, Both Hands, Both Feet**, and **5-Finger** (`Thumb`, `Index`, `Middle`, `Ring`, `Pinkie`) execution.

---

## CHAPTER 4: BACKEND IMPLEMENTATION

### 4.1 Technologies Used
- **Web Framework:** `FastAPI >= 0.110.0`, `Uvicorn >= 0.29.0`, `python-multipart`
- **EEG Signal Processing:** `MNE-Python >= 1.6.0` (EDF loading, CAR, FastICA, FIR/IIR filtering), `SciPy >= 1.10.0` (`loadmat`, Butterworth `sosfiltfilt`, `resample_poly`, kurtosis)
- **Machine Learning & Deep Learning:** `Aeon >= 0.9.0` (MiniRocket), `Scikit-Learn >= 1.3.0` (`RidgeClassifierCV`, `LinearDiscriminantAnalysis`, `SVC`, `SelectKBest`, `StandardScaler`), `PyTorch >= 2.1.0` (`EEGCNNTransformer`), `Joblib >= 1.3.0`

### 4.2 Backend Development
The backend is modularized under `backend/` and `src/`:
- **`backend/config.py`:** Centralizes paths, 21 motor channels (`Fc5..Cp6`), 4-class event mappings (`T1`/`T2` across runs `3–14`), and 5-finger Kaya constants (`200 Hz`, `1.0 s` windows, 5 classes).
- **`backend/preprocessing.py`:**
  - `preprocess_edf_minirocket()`: Picks 21 motor channels, applies CAR, resamples to 128 Hz, runs FastICA (`n_components=15`) to remove high-kurtosis blink/muscle components, and extracts dual-band $\mu$ (8–14 Hz) + $\beta$ (14–30 Hz) 1.5 s subwindows (`[0.5s, 2.0s]` offsets, shape `42 x 192`).
  - `preprocess_edf_fbcsp()`: Resamples to 128 Hz, runs 10-component FastICA, and extracts 21-channel 1.5 s windows for 9-band filter bank CSP (`4–8` to `28–32 Hz`).
  - `preprocess_mat_5finger()`: Extracts 21 EEG channels from Kaya `.mat` struct `o`, applies 1–40 Hz bandpass + CAR, resamples to 200 Hz, and slices 1.0 s (`200`-sample) trials at markers `1–5`.
- **`backend/inference.py`:** Implements `predict_edf_minirocket()`, `predict_edf_fbcsp()`, `predict_edf_compare()` (computes trial-level agreement % between Basepaper and Novelty), and `predict_mat_5finger()` (loads `EEGCNNTransformer` and computes 5-finger softmax probabilities).
- **`backend/main.py`:** Exposes `GET /`, `GET /api/health`, `GET /api/models`, `GET /api/benchmarks`, `GET /api/samples`, `GET /api/real-signals`, `POST /api/predict?model_mode=...`, and `POST /api/ask`.

### 4.3 Model Artifacts & Storage Details
Instead of a relational database, NeuroMove uses structured filesystem persistence optimized for low-latency ML serving:

| Storage Path | Format | Count | Purpose |
| :--- | :--- | :---: | :--- |
| `models/minirocket/` | `.joblib` | 10 | Per-subject MiniRocket (1,000 kernels) + Scaler + RidgeClassifierCV (`S002..S094`) |
| `models/fbcsp_lda/` | `.joblib` | 11 | 10 per-subject + 1 `GLOBAL_fbcsp_lda.joblib` (9-band CSP + SelectKBest + Shrinkage LDA/SVC) |
| `models/cnn_transformer_5f/` | `.pt` | 20 | 19 per-session + 1 global `cnn_transformer_5f.pt` PyTorch state dicts |
| `data/processed/` | `.npz` | 10 | Preprocessed 42-channel $\mu/\beta$ trial tensors (`S002.npz..S094.npz`) |
| `reports/` | `.json`, `.png` | 4 | Verified evaluation metrics (`fbcsp_lda_results.json`, `cnn_transformer_5f_results.json`, diagrams) |

---

## CHAPTER 5: IMPLEMENTATION AND OUTPUTS

### 5.1 Project Implementation
The unified project is located at `neuromove_combined/` and launches with a single command:
```powershell
python -m backend.main
```
Upon startup, FastAPI loads availability metadata for all **41 trained models** (`10` MiniRocket, `11` FBCSP+LDA, `20` CNN+Transformer) and serves the Bioluminescent Lab UI on `http://127.0.0.1:8000` (auto-incrementing if port 8000 is occupied).

### 5.2 Visual Outputs & Screenshots

#### 5.2.1 Novelty Evaluation Summary (4-Class FBCSP+LDA & 5-Finger CNN+Transformer)
![NeuroMove Novelty Summary](C:/Users/Vijval%20Goud/.gemini/antigravity/brain/2d56594c-23d5-4c74-b33e-bd982db2bf21/novelty_summary.png)

> **Note for Final Submission:** Insert your captured browser screenshots of the live running UI (`http://127.0.0.1:8000` or `:8001`) below:
> - *Figure 5.1: Hero Section & 360° Interactive Brain*
> - *Figure 5.2: Dual-Branch Decoder (.EDF Side-by-Side Comparison & .MAT 5-Finger Output)*
> - *Figure 5.3: 4-Model Benchmarks & Confusion Matrix*
> - *Figure 5.4: Live Brain Stimulation & Motor Execution Demo (03/04)*

### 5.3 Experimental Results (Real Verified Values)

#### Table 5.1: Overall 4-Model Performance Comparison
| Model | Branch | Dataset & Task | Mean Train Acc | Mean Test / CV Acc | Peak Subject / Session | CPU Latency |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **MiniRocket + Ridge** | Basepaper | PhysioNet 4-Class (80/20) | **99.31%** | **86.67%** | `S002` (**100.00%**) | 1.34 ms |
| **MiniRocket + Ridge** | Basepaper | PhysioNet 4-Class (10-Fold CV) | 99.23% | 81.89% | `S072` (93.33%) | 1.34 ms |
| **CNN-LSTM Regularized** | Basepaper | PhysioNet 4-Class (80/20) | 95.28% | 68.33% | `S029` (88.89%) | 8.89 ms |
| **9-Band FBCSP + Shrinkage LDA** | **Novelty** | PhysioNet 4-Class (Group CV) | 95.79% | **82.50%** | `S029` (**97.22%**) | **0.16 ms** |
| **Multi-Scale CNN + Transformer** | **Novelty** | Kaya 2018 5-Finger (`.mat`, 5-Fold) | 89.07% | **50.76%** *(vs 20% chance)* | `5F-SubjectE-160415` (**68.50%**) | 2.05 ms |

#### Table 5.2: Per-Subject 4-Class Results (PhysioNet EEGMMIDB, 10 Subjects)
| Subject | MiniRocket 80/20 Test | MiniRocket 10-Fold CV | CNN-LSTM 80/20 Test | Novelty FBCSP+LDA Test | FBCSP+LDA Macro AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **S002** | **100.00%** | 88.89% | 66.67% | 81.67% | 0.9769 |
| **S004** | 94.44% | 74.44% | 61.11% | 77.22% | 0.9368 |
| **S007** | 83.33% | 84.44% | 83.33% | **92.22%** | 0.9798 |
| **S029** | 83.33% | 86.67% | **88.89%** | **97.22%** | **1.0000** |
| **S034** | 66.67% | 66.67% | 61.11% | 71.67% | 0.9180 |
| **S042** | 83.33% | 80.00% | 66.67% | 81.67% | 0.9647 |
| **S062** | 88.89% | 85.56% | 61.11% | 86.67% | 0.9814 |
| **S072** | 94.44% | **93.33%** | 83.33% | **90.56%** | 0.9825 |
| **S085** | 88.89% | 85.56% | 61.11% | 73.89% | 0.9425 |
| **S094** | 83.33% | 73.33% | 50.00% | 72.22% | 0.9286 |
| **Mean** | **86.67%** | **81.89%** | **68.33%** | **82.50%** | **0.9611** |

#### Table 5.3: Top 5-Finger Sessions (Kaya 2018 `.mat`, 5-Fold Trial CV, 20% Chance Baseline)
| Session File | Trials | Train Acc | 5-Fold Test Acc | Macro F1 | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `5F-SubjectE-160415-5St-SGLHand-HFREQ.mat` | 946 | 96.86% | **68.50%** | 67.96% | 3.21 ms |
| `5F-SubjectC-160429-5St-SGLHand-HFREQ.mat` | 941 | 95.96% | **67.16%** | 66.85% | 1.63 ms |
| `5F-SubjectA-160405-5St-SGLHand.mat` | 959 | 95.02% | **66.22%** | 65.45% | 1.08 ms |
| `5F-SubjectC-151204-5St-SGLHand.mat` | 958 | 94.21% | 61.49% | 61.28% | 2.43 ms |
| `5F-SubjectE-160321-5St-SGLHand-HFREQ.mat` | 956 | 90.06% | 57.64% | 57.26% | 3.83 ms |
| **19-Session Mean** | **~950** | **89.07%** | **50.76%** | **50.18%** | **2.05 ms** |

#### 5.3.1 Live End-to-End Inference Verification
- **PhysioNet `.edf` Side-by-Side Comparison (`S072R04.edf`, 15 trials):**
  - MiniRocket + Ridge Accuracy: **100.0%**
  - FBCSP + Shrinkage LDA Accuracy: **93.3%**
  - Cross-Model Trial Agreement: **93.3%**
- **Kaya 5-Finger `.mat` Inference (`5F-SubjectE-160415-5St-SGLHand-HFREQ.mat`, 946 trials):**
  - CNN + Transformer Live Accuracy: **90.7%** (dominant predicted class: `Thumb`)

---

## CHAPTER 6: CONCLUSION AND FUTURE SCOPE

### 6.1 Conclusion
**NeuroMove (Project ID: G1437)** successfully bridges offline Motor Imagery EEG research and real-time interactive BCI deployment in a single unified 3-tier platform. By enforcing leakage-free trial-grouped evaluation, we demonstrated that:
1. **MiniRocket + Ridge** (**86.67%** 80/20 test, **81.89%** 10-fold CV) outperforms the **CNN-LSTM** deep baseline (**68.33%**) by **+18.34%** while running **6.6$\times$ faster** on CPU (**1.34 ms** vs **8.89 ms**).
2. Our **Novelty 9-Band FBCSP + Shrinkage LDA** achieves **82.50%** mean CV accuracy (peaking at **97.22%** on `S029`) at just **0.16 ms/sample**, outperforming MiniRocket 10-fold CV with zero-leakage Euclidean Alignment.
3. Our **Novelty 5-Finger Multi-Scale CNN + Transformer** extends command granularity from 4 gross limb classes to 5 individual fingers (`50.76%` mean CV, `68.50%` peak on Subject E vs. `20.00%` chance), and all 41 models operate seamlessly inside a single FastAPI web prototype with a live graphical Brain Stimulation & Motor Execution Demo.

### 6.2 Future Scope
1. **Live Hardware Streaming (LSL / OpenBCI):** Connect Lab Streaming Layer (LSL) headsets for real-time closed-loop neurofeedback rather than file-based `.edf`/`.mat` uploads.
2. **Cross-Subject Foundation Pretraining:** Scale the CNN+Transformer and Euclidean-aligned FBCSP pipelines across all 109 PhysioNet subjects for zero-calibration new-user decoding.
3. **Robotic Prosthetic / Exoskeleton Actuation:** Map the decoded 4-class and 5-finger WebSocket/REST outputs to an Arduino/ROS2 robotic hand for physical rehabilitation trials.
