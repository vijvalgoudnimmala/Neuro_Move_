import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHYSIONET_DIR = Path(os.environ.get("PHYSIONET_DIR", r"C:\dataset"))
KAYA_5F_DIR = Path(os.environ.get("KAYA_5F_DIR", r"C:\Users\Vijval Goud\OneDrive\Desktop\dataset_v1"))

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

# Branch 2: All 10 PhysioNet subjects on pure imagined runs (highest 10-subject test accuracy)
SUBJECTS_4CLASS = [72, 62, 85, 29, 2, 4, 7, 42, 94, 34]
RUNS_4CLASS = [4, 6, 8, 10, 12, 14]
TARGET_SFREQ_4CLASS = 128
SUBWINDOW_OFFSETS = [0.5, 2.0]
WINDOW_SEC_4CLASS = 1.5

MOTOR_CHANNELS = [
    "Fc5", "Fc3", "Fc1", "Fcz", "Fc2", "Fc4", "Fc6",
    "C5",  "C3",  "C1",  "Cz",  "C2",  "C4",  "C6",
    "Cp5", "Cp3", "Cp1", "Cpz", "Cp2", "Cp4", "Cp6",
]

CLASSES_4 = ["Left Fist", "Right Fist", "Both Fists", "Both Feet"]
EVENT_TO_4CLASS = {
    (3, "T1"): 0, (4, "T1"): 0, (7, "T1"): 0, (8, "T1"): 0, (11, "T1"): 0, (12, "T1"): 0,
    (3, "T2"): 1, (4, "T2"): 1, (7, "T2"): 1, (8, "T2"): 1, (11, "T2"): 1, (12, "T2"): 1,
    (5, "T1"): 2, (6, "T1"): 2, (9, "T1"): 2, (10, "T1"): 2, (13, "T1"): 2, (14, "T1"): 2,
    (5, "T2"): 3, (6, "T2"): 3, (9, "T2"): 3, (10, "T2"): 3, (13, "T2"): 3, (14, "T2"): 3,
}

FBCSP_BANDS = [
    (4.0, 8.0), (8.0, 12.0), (12.0, 16.0),
    (16.0, 20.0), (20.0, 24.0), (24.0, 32.0),
]
CSP_COMPONENTS_PER_BAND = 4

# Branch 1: 5-Finger Kaya 2018 (CNN + Transformer)
CLASSES_5F = ["Thumb", "Index", "Middle", "Ring", "Pinkie"]
KAYA_TARGET_SFREQ = 200
KAYA_TRIAL_SEC = 1.0
KAYA_BAND = (1.0, 40.0)