"""
Rede neural residual para damas brasileiras (estilo AlphaZero).

Arquitetura:
  - Input: 6 planos 8x8
  - Body: N blocos residuais com conv 3x3, batch norm, ReLU
  - Policy head: probabilidade de cada lance (32*32 = 1024 ações)
  - Value head: probabilidade de vitória (-1 a +1)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Bloco residual: conv3x3 -> BN -> ReLU -> conv3x3 -> BN -> skip -> ReLU."""

    def __init__(self, num_filters: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(num_filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual)
        return out


class DamaNet(nn.Module):
    """
    Rede dual-headed para damas brasileiras.

    Args:
        num_residual_blocks: número de blocos residuais (padrão 6)
        num_filters: filtros por camada convolucional (padrão 64)
        input_planes: planos de entrada (padrão 6)
        action_size: tamanho do espaço de ações (padrão 1024)
    """

    def __init__(
        self,
        num_residual_blocks: int = 6,
        num_filters: int = 64,
        input_planes: int = 6,
        action_size: int = 1024,
    ) -> None:
        super().__init__()

        # Camada de entrada
        self.conv_input = nn.Conv2d(input_planes, num_filters, 3, padding=1, bias=False)
        self.bn_input = nn.BatchNorm2d(num_filters)

        # Blocos residuais
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(num_filters) for _ in range(num_residual_blocks)]
        )

        # Policy head
        self.policy_conv = nn.Conv2d(num_filters, 2, 1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * 8 * 8, action_size)

        # Value head
        self.value_conv = nn.Conv2d(num_filters, 1, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(1 * 8 * 8, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: tensor (batch, 6, 8, 8)

        Returns:
            policy_logits: (batch, 1024) — logits brutos (aplicar mask antes de softmax)
            value: (batch, 1) — valor entre -1 e +1
        """
        # Body
        out = F.relu(self.bn_input(self.conv_input(x)))
        out = self.residual_blocks(out)

        # Policy head
        p = F.relu(self.policy_bn(self.policy_conv(out)))
        p = p.view(p.size(0), -1)
        policy_logits = self.policy_fc(p)

        # Value head
        v = F.relu(self.value_bn(self.value_conv(out)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))

        return policy_logits, value
