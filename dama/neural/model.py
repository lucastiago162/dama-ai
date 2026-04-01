"""
Arquitetura da rede neural para avaliação de posições de damas.

DamaNet: MLP residual otimizado para CPU.
  Entrada : 161 features (5 planos × 32 casas + 1 bit de turno)
  Saída   : 1 valor em [-1, +1] (tanh) — perspectiva das brancas

Escolha de MLP em vez de CNN:
  - Inferência em CPU é muito mais rápida para MLP pequeno
  - O tabuleiro de damas não tem a mesma estrutura local do Go/xadrez
  - Residual connections evitam vanishing gradient sem aumentar custo de inferência
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .encoding import INPUT_SIZE


class ResidualBlock(nn.Module):
    """Bloco residual: Linear → BN → ReLU → Linear → BN + skip connection."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(size, size),
            nn.BatchNorm1d(size),
            nn.ReLU(inplace=True),
            nn.Linear(size, size),
            nn.BatchNorm1d(size),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.block(x))


class DamaNet(nn.Module):
    """Rede neural principal para avaliação de posições de damas.

    Arquitetura:
        Input(161) → Linear(256) → BN → ReLU
                  → ResBlock(256) × n_blocks
                  → Linear(128) → BN → ReLU
                  → Linear(1) → Tanh

    Args:
        hidden_size : largura das camadas ocultas (padrão 256)
        n_blocks    : número de blocos residuais (padrão 4)
    """

    def __init__(self, hidden_size: int = 256, n_blocks: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_blocks = n_blocks

        self.input_layer = nn.Sequential(
            nn.Linear(INPUT_SIZE, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(inplace=True),
        )

        self.residual_tower = nn.Sequential(
            *[ResidualBlock(hidden_size) for _ in range(n_blocks)]
        )

        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: tensor de shape (batch, 161)
        Returns:
            tensor de shape (batch, 1) com valores em [-1, +1]
        """
        x = self.input_layer(x)
        x = self.residual_tower(x)
        return self.value_head(x)

    def predict_value(self, x: torch.Tensor) -> torch.Tensor:
        """Inferência com grad desligado. Retorna shape (batch,)."""
        with torch.no_grad():
            return self.forward(x).squeeze(1)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
