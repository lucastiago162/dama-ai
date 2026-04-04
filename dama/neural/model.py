"""
Arquitetura da rede neural para avaliação de posições de damas.

DamaNet: MLP residual otimizado para CPU, com duas cabeças de saída:
  - Value head : 1 valor em [-1, +1] (tanh) — perspectiva das brancas
  - Policy head: logits (1024,) — um por par (from_sq, to_sq)

Entrada : 161 features (5 planos × 32 casas + 1 bit de turno)

Escolha de MLP em vez de CNN:
  - Inferência em CPU é muito mais rápida para MLP pequeno
  - O tabuleiro de damas não tem a mesma estrutura local do Go/xadrez
  - Residual connections evitam vanishing gradient sem aumentar custo de inferência

Policy head:
  O MCTS usa os logits da policy como priors P(s,a) na fórmula PUCT,
  substituindo a política uniforme anterior. Isso direciona as simulações
  para lances promissores desde o início, acelerando a convergência.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .encoding import INPUT_SIZE, POLICY_SIZE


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
        Input(161) → Linear(hidden) → BN → ReLU
                  → ResBlock(hidden) × n_blocks
                  → bifurca em dois cabeçalhos:

        Value head:
            Linear(hidden→128) → BN → ReLU → Linear(128→1) → Tanh

        Policy head:
            Linear(hidden→128) → BN → ReLU → Linear(128→POLICY_SIZE)
            (logits brutos; softmax aplicado externamente sobre lances legais)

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

        # Cabeça de valor: estima resultado do jogo em [-1, +1]
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Tanh(),
        )

        # Cabeça de política: logits por par (from_sq, to_sq)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, POLICY_SIZE),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: tensor de shape (batch, 161)

        Returns:
            value        : tensor (batch, 1) com valores em [-1, +1]
            policy_logits: tensor (batch, POLICY_SIZE) com logits brutos
        """
        x = self.input_layer(x)
        x = self.residual_tower(x)
        return self.value_head(x), self.policy_head(x)

    def predict_value(self, x: torch.Tensor) -> torch.Tensor:
        """Inferência de valor com grad desligado. Retorna shape (batch,)."""
        with torch.no_grad():
            value, _ = self.forward(x)
            return value.squeeze(1)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
