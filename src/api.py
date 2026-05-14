"""
API REST para clasificación de arritmias ECG con ResNet 1D.

Endpoints:
    GET  /health   — healthcheck
    POST /predict  — recibe una serie temporal (187 valores) y devuelve la clasificación

Uso:
    uvicorn src.api:app --host 0.0.0.0 --port 8000
"""

import os
from typing import List

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model import ResNet1D

# ── Configuración ─────────────────────────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", "models/resnet1d_best.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["Normal (N)", "Supraventricular (S)", "Ventricular (V)",
               "Fusión (F)", "Desconocido (Q)"]

# ── Carga del modelo ─────────────────────────────────────────────────────────
app = FastAPI(
    title="ECG Arrhythmia Classifier",
    description="Clasificación de latidos ECG en 5 categorías usando ResNet 1D entrenada con MIT-BIH.",
    version="1.0.0",
)

model: ResNet1D | None = None


@app.on_event("startup")
def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        print(f"⚠ Modelo no encontrado en {MODEL_PATH}. El endpoint /predict no estará disponible.")
        return
    model = ResNet1D(n_classes=5).to(DEVICE)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"✓ Modelo cargado desde {MODEL_PATH} en {DEVICE}")


# ── Schemas ───────────────────────────────────────────────────────────────────
class ECGInput(BaseModel):
    """Serie temporal de un latido ECG (187 puntos temporales a ~125 Hz)."""
    signal: List[float] = Field(
        ...,
        min_length=187,
        max_length=187,
        description="187 valores numéricos representando un latido cardíaco.",
    )


class PredictionOutput(BaseModel):
    predicted_class: int
    class_name: str
    confidence: float
    probabilities: dict


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Healthcheck del servicio."""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": str(DEVICE),
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: ECGInput):
    """
    Clasifica un latido ECG en una de 5 categorías de arritmia.

    Devuelve la clase predicha, su nombre, la confianza (probabilidad)
    y las probabilidades para todas las clases.
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Modelo no disponible. Asegúrate de que existe en {MODEL_PATH}.",
        )

    # Preprocesar: normalización min-max + reshape (1, 1, 187)
    signal = np.array(input_data.signal, dtype=np.float32)
    xmin, xmax = signal.min(), signal.max()
    if xmax - xmin > 0:
        signal = (signal - xmin) / (xmax - xmin)
    tensor = torch.tensor(signal).unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1, 1, 187)

    # Inferencia
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    pred_class = int(probs.argmax())

    return PredictionOutput(
        predicted_class=pred_class,
        class_name=CLASS_NAMES[pred_class],
        confidence=round(float(probs[pred_class]), 4),
        probabilities={CLASS_NAMES[i]: round(float(p), 4) for i, p in enumerate(probs)},
    )
