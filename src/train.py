"""
Entrenamiento de ResNet 1D para clasificación de arritmias ECG.

Uso:
    python src/train.py                          # entrena con defaults
    python src/train.py --epochs 30 --batch 128  # override de hiperparámetros

Métricas logueadas en W&B:
    - Loss (train/val)
    - Accuracy (val)
    - F1-Macro (train/val)
    - Clinical Recall Score (val) — métrica principal de early stopping
      CR = 0.40·Recall_V + 0.35·Recall_F + 0.25·Recall_S

El modelo con mejor Clinical Recall se guarda en models/resnet1d_best.pt
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wandb
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    recall_score,
)
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from model import ResNet1D


# ── Configuración de dispositivo ──────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["Normal (N)", "Supraventricular (S)", "Ventricular (V)",
               "Fusión (F)", "Desconocido (Q)"]

# ── Pesos clínicos para la métrica de recall ──────────────────────────────────
CLINICAL_WEIGHTS = {
    1: 0.25,  # Supraventricular
    2: 0.40,  # Ventricular  ← mayor riesgo
    3: 0.35,  # Fusión       ← más difícil
}


def clinical_recall_score(y_true, y_pred) -> float:
    """
    Recall ponderado por peligrosidad clínica.
    CR = 0.40·Recall_V + 0.35·Recall_F + 0.25·Recall_S
    """
    recalls = recall_score(
        y_true, y_pred, average=None, zero_division=0, labels=list(range(5))
    )
    return sum(w * recalls[cls] for cls, w in CLINICAL_WEIGHTS.items())


# ── Carga de datos ────────────────────────────────────────────────────────────
def load_mitbih(data_dir: str = "data"):
    """Carga los CSV del dataset MIT-BIH y devuelve (X_train, y_train, X_test, y_test)."""
    train_path = os.path.join(data_dir, "mitbih_train.csv")
    test_path = os.path.join(data_dir, "mitbih_test.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(
            f"No se encontraron los CSVs en '{data_dir}/'. "
            "Descarga el dataset MIT-BIH (shayanfazeli/heartbeat en Kaggle) "
            "y coloca mitbih_train.csv y mitbih_test.csv en la carpeta data/."
        )

    df_train = pd.read_csv(train_path, header=None)
    df_test = pd.read_csv(test_path, header=None)

    X_train = df_train.iloc[:, :-1].values.astype(np.float32)
    y_train = df_train.iloc[:, -1].values.astype(np.int64)
    X_test = df_test.iloc[:, :-1].values.astype(np.float32)
    y_test = df_test.iloc[:, -1].values.astype(np.int64)

    return X_train, y_train, X_test, y_test


def normalize(X: np.ndarray) -> np.ndarray:
    """Normalización min-max por muestra."""
    xmin = X.min(1, keepdims=True)
    xmax = X.max(1, keepdims=True)
    return (X - xmin) / np.where(xmax - xmin == 0, 1, xmax - xmin)


def prepare_loaders(X_train, y_train, X_test, y_test, batch_size: int = 256):
    """Prepara DataLoaders con WeightedRandomSampler para equilibrar clases."""
    X_tr = normalize(X_train).astype(np.float32)
    X_te = normalize(X_test).astype(np.float32)

    X_tr_t = torch.tensor(X_tr).unsqueeze(1)   # (N, 1, 187)
    X_te_t = torch.tensor(X_te).unsqueeze(1)
    y_tr_t = torch.tensor(y_train, dtype=torch.long)
    y_te_t = torch.tensor(y_test, dtype=torch.long)

    train_ds = TensorDataset(X_tr_t, y_tr_t)
    test_ds = TensorDataset(X_te_t, y_te_t)

    # WeightedRandomSampler — equilibra los batches (~20% por clase)
    sample_weights = 1.0 / np.bincount(y_train)[y_train]
    sampler = WeightedRandomSampler(
        torch.tensor(sample_weights, dtype=torch.float),
        len(train_ds),
        replacement=True,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, train_ds, test_ds


# ── Bucle de entrenamiento ────────────────────────────────────────────────────
def train(args):
    print(f"Dispositivo: {DEVICE}")

    # Datos
    X_train, y_train, X_test, y_test = load_mitbih(args.data_dir)
    train_loader, test_loader, train_ds, test_ds = prepare_loaders(
        X_train, y_train, X_test, y_test, batch_size=args.batch_size
    )
    print(f"Train: {len(train_ds):,} muestras | Test: {len(test_ds):,} muestras")

    # Modelo
    model = ResNet1D(n_classes=5).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ResNet 1D — parámetros: {n_params:,}")

    # Optimización (misma config que el notebook)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # ── W&B ───────────────────────────────────────────────────────────────────
    wandb.init(
        project=args.wandb_project,
        name=f"resnet1d-lr{args.lr}-bs{args.batch_size}",
        config={
            "architecture": "ResNet1D",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "label_smoothing": 0.05,
            "patience": args.patience,
            "optimizer": "Adam",
            "scheduler": "CosineAnnealingLR",
            "sampler": "WeightedRandomSampler",
            "device": str(DEVICE),
            "n_parameters": n_params,
            "dataset": "MIT-BIH Arrhythmia",
            "n_train": len(train_ds),
            "n_test": len(test_ds),
        },
    )
    wandb.watch(model, log="gradients", log_freq=50)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_cr, best_state, wait = 0.0, None, 0
    os.makedirs(args.model_dir, exist_ok=True)
    save_path = os.path.join(args.model_dir, "resnet1d_best.pt")

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        # ── Train ──
        model.train()
        tl, preds_tr, trues_tr = 0.0, [], []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            tl += loss.item() * len(yb)
            preds_tr.append(out.argmax(1).cpu())
            trues_tr.append(yb.cpu())
        scheduler.step()

        tr_loss = tl / len(train_ds)
        tr_preds = torch.cat(preds_tr).numpy()
        tr_trues = torch.cat(trues_tr).numpy()
        tr_f1 = f1_score(tr_trues, tr_preds, average="macro", zero_division=0)

        # ── Validación ──
        model.eval()
        vl, preds_v, trues_v = 0.0, [], []
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                loss = criterion(out, yb)
                vl += loss.item() * len(yb)
                preds_v.append(out.argmax(1).cpu())
                trues_v.append(yb.cpu())

        val_loss = vl / len(test_ds)
        val_preds = torch.cat(preds_v).numpy()
        val_trues = torch.cat(trues_v).numpy()
        val_f1 = f1_score(val_trues, val_preds, average="macro", zero_division=0)
        val_acc = accuracy_score(val_trues, val_preds)
        val_cr = clinical_recall_score(val_trues, val_preds)

        # Recalls por clase para W&B
        val_recalls = recall_score(
            val_trues, val_preds, average=None, zero_division=0, labels=list(range(5))
        )

        # ── Log a W&B ──
        wandb.log({
            "epoch": ep,
            "lr": scheduler.get_last_lr()[0],
            "train/loss": tr_loss,
            "train/f1_macro": tr_f1,
            "val/loss": val_loss,
            "val/f1_macro": val_f1,
            "val/accuracy": val_acc,
            "val/clinical_recall": val_cr,
            "val/recall_supraventricular": val_recalls[1],
            "val/recall_ventricular": val_recalls[2],
            "val/recall_fusion": val_recalls[3],
        })

        # ── Early stopping por Clinical Recall ──
        if val_cr > best_cr + 1e-4:
            best_cr = val_cr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
            torch.save(best_state, save_path)
        else:
            wait += 1
            if wait >= args.patience:
                print(f"  Early stopping en época {ep}")
                break

        if ep % 5 == 0 or ep == 1:
            print(
                f"[{ep:>3}] loss={tr_loss:.4f}/{val_loss:.4f}  "
                f"F1={tr_f1:.4f}/{val_f1:.4f}  "
                f"CR={val_cr:.4f}  best_CR={best_cr:.4f}"
            )

    elapsed = time.time() - t0

    # ── Evaluación final ──────────────────────────────────────────────────────
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    print(f"\nEntrenamiento: {elapsed:.0f}s | Mejor Clinical Recall: {best_cr:.4f}")
    print(f"Modelo guardado en: {save_path}")

    # Classification report final
    model.eval()
    preds_final, trues_final = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            preds_final.append(model(xb.to(DEVICE)).argmax(1).cpu())
            trues_final.append(yb)
    y_pred = torch.cat(preds_final).numpy()
    y_true = torch.cat(trues_final).numpy()

    print("\n" + classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))

    # Log de métricas finales a W&B
    wandb.summary["best_clinical_recall"] = best_cr
    wandb.summary["best_accuracy"] = accuracy_score(y_true, y_pred)
    wandb.summary["best_f1_macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    wandb.finish()

    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Entrenamiento ResNet 1D — ECG Arritmias")
    parser.add_argument("--epochs", type=int, default=60, help="Épocas máximas")
    parser.add_argument("--patience", type=int, default=15, help="Paciencia early stopping")
    parser.add_argument("--batch-size", type=int, default=256, help="Tamaño de batch")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--data-dir", type=str, default="data", help="Carpeta con CSVs")
    parser.add_argument("--model-dir", type=str, default="models", help="Carpeta para guardar .pt")
    parser.add_argument("--wandb-project", type=str, default="ecg-resnet1d-mlops",
                        help="Nombre del proyecto en W&B")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
