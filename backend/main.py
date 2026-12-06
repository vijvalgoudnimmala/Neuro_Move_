"""Unified FastAPI server for NeuroMove Combined (Basepaper 4-Class + Novelty 5-Finger & FBCSP+LDA)."""
import os
import socket
import tempfile
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.benchmarks import BENCHMARKS, answer_metric_question
from backend.config import FRONTEND_DIR, KAYA_5F_DIR, RAW_DIR
from backend.inference import (
    extract_real_eeg_showcase,
    list_available_models,
    predict_edf_compare,
    predict_edf_fbcsp,
    predict_edf_minirocket,
    predict_mat_5finger,
)

app = FastAPI(title="NeuroMove Unified Dual-Branch MI-EEG BCI API", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

EDF_SAMPLE_CANDIDATES = [
    ("S072R04.edf", "S072", "Left vs Right Fist"),
    ("S072R06.edf", "S072", "Both Fists vs Feet"),
    ("S002R04.edf", "S002", "Left vs Right Fist"),
    ("S004R06.edf", "S004", "Both Fists vs Feet"),
    ("S062R04.edf", "S062", "Left vs Right Fist"),
    ("S029R04.edf", "S029", "Left vs Right Fist"),
]

MAT_SAMPLE_CANDIDATES = [
    ("5F-SubjectE-160415-5St-SGLHand-HFREQ.mat", "Subject E", "5-Finger (68.5% CV)"),
    ("5F-SubjectC-160429-5St-SGLHand-HFREQ.mat", "Subject C", "5-Finger (67.2% CV)"),
    ("5F-SubjectA-160405-5St-SGLHand.mat", "Subject A", "5-Finger (66.2% CV)"),
    ("5F-SubjectI-160719-5St-SGLHand-HFREQ.mat", "Subject I", "5-Finger (56.9% CV)"),
]


class AskPayload(BaseModel):
    question: str


def _dispatch_edf(edf_path: Path, display_name: str, model_mode: str):
    mode = (model_mode or "compare").lower()
    if mode == "minirocket":
        return predict_edf_minirocket(edf_path, display_name)
    if mode == "fbcsp_lda":
        return predict_edf_fbcsp(edf_path, display_name)
    return predict_edf_compare(edf_path, display_name)


@app.get("/")
def serve_frontend():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/styles.css")
def serve_styles():
    return FileResponse(str(FRONTEND_DIR / "styles.css"), media_type="text/css")


@app.get("/app.js")
def serve_app_js():
    return FileResponse(str(FRONTEND_DIR / "app.js"), media_type="application/javascript")


@app.get("/api/health")
def health():
    models = list_available_models()
    return {
        "status": "ok",
        "models_loaded": models["total_count"],
        "models_breakdown": {
            "minirocket": len(models["minirocket"]),
            "fbcsp_lda": len(models["fbcsp_lda"]),
            "cnn_transformer_5f": len(models["cnn_transformer_5f"]),
        },
    }


@app.get("/api/models")
def get_models():
    return list_available_models()


@app.get("/api/benchmarks")
def get_benchmarks():
    return BENCHMARKS


@app.get("/api/real-signals")
def get_real_signals(subject: str = Query("S072")):
    try:
        return extract_real_eeg_showcase(subject)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/samples")
def get_samples():
    edf_samples = []
    if RAW_DIR.exists():
        for fname, subj, hint in EDF_SAMPLE_CANDIDATES:
            if (RAW_DIR / subj / fname).exists():
                edf_samples.append({"filename": fname, "subject": subj, "task_hint": hint, "file_type": "edf"})

    mat_samples = []
    if KAYA_5F_DIR.exists():
        for fname, subj, hint in MAT_SAMPLE_CANDIDATES:
            if (KAYA_5F_DIR / fname).exists():
                mat_samples.append({"filename": fname, "subject": subj, "task_hint": hint, "file_type": "mat"})

    return {"samples": edf_samples, "mat_samples": mat_samples}


@app.post("/api/ask")
def ask_metrics(payload: AskPayload):
    return answer_metric_question(payload.question)


@app.post("/api/predict")
async def predict_file(
    file: UploadFile = File(...),
    model_mode: str = Query("compare", description="For .edf: compare | minirocket | fbcsp_lda. Ignored for .mat."),
):
    fname = file.filename or "upload.edf"
    ext = Path(fname).suffix.lower()
    if ext not in (".edf", ".mat"):
        raise HTTPException(status_code=400, detail="Please upload a .edf (4-class) or .mat (5-finger) file.")

    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    tmp_path = Path(tmp.name)
    try:
        tmp.write(await file.read())
        tmp.close()
        if ext == ".edf":
            return _dispatch_edf(tmp_path, fname, model_mode)
        return predict_mat_5finger(tmp_path, fname)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"EEG decoding failed: {exc}")
    finally:
        if tmp_path.exists():
            os.unlink(tmp_path)


@app.post("/api/predict-sample")
def predict_sample(
    filename: str = Query(...),
    model_mode: str = Query("compare"),
):
    edf_allowed = {fname: subj for fname, subj, _ in EDF_SAMPLE_CANDIDATES}
    if filename in edf_allowed:
        sample_path = RAW_DIR / edf_allowed[filename] / filename
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail=f"Sample EDF not found at {sample_path}")
        return _dispatch_edf(sample_path, filename, model_mode)

    mat_allowed = {fname for fname, _, _ in MAT_SAMPLE_CANDIDATES}
    if filename in mat_allowed:
        sample_path = KAYA_5F_DIR / filename
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail=f"Sample .mat not found at {sample_path}")
        return predict_mat_5finger(sample_path, filename)

    raise HTTPException(status_code=404, detail="Sample file not in allowed demo list.")


def _find_free_port(start_port: int = 8000, max_tries: int = 20) -> int:
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


if __name__ == "__main__":
    env_port = os.environ.get("PORT")
    port = int(env_port) if env_port else _find_free_port(8000)
    host = "0.0.0.0" if env_port else "127.0.0.1"
    print(f"NeuroMove Unified Prototype running at http://{host}:{port}")
    uvicorn.run("backend.main:app", host=host, port=port, reload=False)
