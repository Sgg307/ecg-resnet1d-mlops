"""
ResNet 1D para clasificación de latidos ECG (MIT-BIH).

Arquitectura:
  3 bloques residuales (1→64→128→128) con kernels decrecientes (8→5→3)
  que capturan patrones a distintas escalas temporales del pulso cardíaco.
  Cada bloque aplica skip connection: y = F(x) + shortcut(x).

Entrada esperada: tensor (batch, 1, 187)  — 187 muestras temporales a ~125 Hz.
Salida:           tensor (batch, 5)       — logits para 5 clases de arritmia.
"""

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """Bloque residual con 3 convoluciones 1D (kernels 8, 5, 3)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 8, padding="same", bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.Conv1d(out_ch, out_ch, 5, padding="same", bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.Conv1d(out_ch, out_ch, 3, padding="same", bias=False),
            nn.BatchNorm1d(out_ch),
        )
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.path(x) + self.shortcut(x))


class ResNet1D(nn.Module):
    """
    ResNet 1D para clasificación de arritmias ECG.

    Clases:
        0 — Normal (N)
        1 — Supraventricular (S)
        2 — Ventricular (V)
        3 — Fusión (F)
        4 — Desconocido / marcapasos (Q)
    """

    CLASS_NAMES = ["Normal", "Supraventricular", "Ventricular", "Fusión", "Desconocido"]

    def __init__(self, n_classes: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            ResBlock(1, 64),
            nn.Dropout(0.2),
            ResBlock(64, 128),
            nn.Dropout(0.2),
            ResBlock(128, 128),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


if __name__ == "__main__":
    model = ResNet1D()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ResNet 1D — parámetros: {n_params:,}")
    dummy = torch.randn(2, 1, 187)
    out = model(dummy)
    print(f"Input: {dummy.shape} → Output: {out.shape}")
