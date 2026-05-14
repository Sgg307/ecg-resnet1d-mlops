"""
Tests para la API de clasificación de arritmias ECG.

Ejecutar:
    pytest tests/test_api.py -v
"""

import sys
import os

import pytest
from fastapi.testclient import TestClient

# Añadir src/ al path para importar api y model
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from api import app

client = TestClient(app)


def test_health_endpoint():
    """El endpoint /health responde 200 con status ok."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert "device" in data


def test_predict_valid_signal():
    """
    El endpoint /predict acepta una señal de 187 valores y devuelve
    una predicción con la estructura esperada.
    Si el modelo no está cargado, espera un 503.
    """
    # Señal sintética de 187 puntos (simula un latido normal)
    signal = [0.0] * 80 + [0.5, 0.8, 1.0, 0.7, 0.3] + [0.0] * 102
    response = client.post("/predict", json={"signal": signal})

    if response.status_code == 200:
        data = response.json()
        assert "predicted_class" in data
        assert data["predicted_class"] in range(5)
        assert "class_name" in data
        assert "confidence" in data
        assert 0.0 <= data["confidence"] <= 1.0
        assert "probabilities" in data
        assert len(data["probabilities"]) == 5
    else:
        # Sin modelo cargado devuelve 503
        assert response.status_code == 503


def test_predict_invalid_length():
    """El endpoint /predict rechaza señales con longitud != 187."""
    response = client.post("/predict", json={"signal": [0.0] * 100})
    assert response.status_code == 422  # Validation error


def test_predict_empty_body():
    """El endpoint /predict rechaza un body vacío."""
    response = client.post("/predict", json={})
    assert response.status_code == 422
