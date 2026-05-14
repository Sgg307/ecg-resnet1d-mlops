# Clasificación de Series Temporales con ResNet 1D — MLOps

Proyecto MLOps completo para la clasificación de latidos de electrocardiograma (ECG) en 5 categorías de arritmia, utilizando una **ResNet 1D** entrenada sobre el dataset **MIT-BIH Arrhythmia**.

## Contexto clínico

En la clasificación de arritmias, el coste de los errores es asimétrico: un falso negativo (latido patológico clasificado como Normal) puede suponer que un paciente de riesgo se vaya sin tratamiento. Por ello, la métrica principal no es la accuracy sino el **Clinical Recall Score**:

```
CR = 0.40 · Recall_Ventricular + 0.35 · Recall_Fusión + 0.25 · Recall_Supraventricular
```

La ResNet 1D fue seleccionada como mejor modelo con un **CR = 0.9519**, superando a InceptionTime en esta métrica y generando menos falsos positivos en la clase Fusión (la más difícil).

---

## Estructura del proyecto

```
├── src/
│   ├── model.py         # Arquitectura ResNet 1D
│   ├── train.py         # Entrenamiento con logging a W&B
│   └── api.py           # API REST con FastAPI
├── tests/
│   └── test_api.py      # Tests del API con pytest
├── data/                # CSVs del dataset (no versionado)
├── models/              # Checkpoints .pt (generados por train.py)
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 1. Configuración del entorno

```bash
# Clonar el repositorio
git clone https://github.com/Sgg307/ecg-resnet1d-mlops
cd ecg-resnet1d-mlops

# Crear entorno virtual
python -m venv .venv
source .venv/bin/activate    # Linux/Mac
# .venv\Scripts\activate     # Windows

# Instalar dependencias
pip install -r requirements.txt
```

### Datos

Descargar el dataset [MIT-BIH Heartbeat](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) de Kaggle y colocar los archivos en `data/`:

```
data/
├── mitbih_train.csv
└── mitbih_test.csv
```

---

## 2. Entrenamiento

```bash
# Login en Weights & Biases (primera vez)
wandb login

# Entrenamiento con parámetros por defecto
cd src
python train.py

# O con parámetros personalizados
python train.py --epochs 30 --batch-size 128 --lr 1e-3 --wandb-project mi-proyecto
```

El script:
- Carga y normaliza los datos con `WeightedRandomSampler` para equilibrar clases.
- Entrena con `CrossEntropyLoss` (label smoothing 0.05) + `CosineAnnealingLR`.
- Loguea a W&B: loss, accuracy, F1-Macro, Clinical Recall y recall por clase patológica.
- Aplica early stopping por Clinical Recall Score (paciencia = 15 épocas).
- Guarda el mejor modelo en `models/resnet1d_best.pt`.

### Hiperparámetros registrados en W&B

| Parámetro       | Valor por defecto |
|-----------------|-------------------|
| Épocas          | 60                |
| Batch size      | 256               |
| Learning rate   | 3e-4              |
| Weight decay    | 1e-4              |
| Label smoothing | 0.05              |
| Paciencia ES    | 15                |
| Optimizer       | Adam              |
| Scheduler       | CosineAnnealingLR |

---

## 3. API REST

```bash
# Ejecución local (requiere modelo entrenado en models/)
cd src
uvicorn api:app --host 0.0.0.0 --port 8000
```

### Endpoints

| Método | Ruta      | Descripción                                      |
|--------|-----------|--------------------------------------------------|
| GET    | `/health` | Healthcheck — estado del servicio y modelo        |
| POST   | `/predict`| Clasificación de un latido ECG (187 valores)      |

### Ejemplo de uso

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"signal": [0.0, 0.01, 0.02, ..., 0.0]}'
```

Respuesta:

```json
{
  "predicted_class": 0,
  "class_name": "Normal (N)",
  "confidence": 0.9823,
  "probabilities": {
    "Normal (N)": 0.9823,
    "Supraventricular (S)": 0.0054,
    "Ventricular (V)": 0.0031,
    "Fusión (F)": 0.0067,
    "Desconocido (Q)": 0.0025
  }
}
```

---

## 4. Docker

```bash
# Construir la imagen
docker build -t ecg-resnet1d .

# Ejecutar el contenedor
docker run -p 8000:8000 ecg-resnet1d

# Verificar que funciona
curl http://localhost:8000/health
```

---

## 5. Tests

```bash
pytest tests/test_api.py -v
```

---

## 6. Justificación de despliegue

El modelo se entrega como un **contenedor Docker** auto-contenido que expone una API REST lista para producción. Esto permite:

- **Ejecución local** para desarrollo, demo y validación clínica.
- **Despliegue en cloud** (GCP Cloud Run, AWS ECS, Azure Container Apps) sin cambios en el código — basta con hacer push de la imagen al registry correspondiente.
- **Reproducibilidad** total: misma imagen, mismos resultados, independientemente del entorno.
- **Escalabilidad** horizontal: múltiples réplicas del contenedor detrás de un balanceador.

El contenedor incluye healthcheck integrado y se puede integrar en pipelines CI/CD existentes.

---

## Links

| Recurso | URL |
|---------|-----|
| Repositorio GitHub | https://github.com/Sgg307/ecg-resnet1d-mlops |
| Experimento W&B    | https://wandb.ai/sergio-garcia94-universidad-polit-cnica-de-madrid/ecg-resnet1d-mlops/runs/ye77sjnx?nw=nwusersergiogarcia94  |

POR PROBLEMAS AL CREAR LA CUENTA NO CONSIGO PONER EL PROYECTO PÚBLICO, AQUÍ EL LINK DEL REPORT CON LAS GRAFICAS GENERADAS: https://wandb.ai/sergio-garcia94-universidad-polit-cnica-de-madrid/ecg-resnet1d-mlops/reports/MLOPS-Report--VmlldzoxNjg4NTE3NA

---

## Autor

**Sergio García** — Proyecto de Deep Learning / MLOps
