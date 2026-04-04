"""
Codificação de posições de damas para entrada da rede neural.

Representação: 5 planos binários × 32 casas + 1 feature de turno = 161 entradas.

Plano 0: peões brancos      (white_men)
Plano 1: damas brancas      (white_kings)
Plano 2: peões pretos       (black_men)
Plano 3: damas pretas       (black_kings)
Plano 4: perspectiva        (1.0 em todas as casas se vez das brancas, 0.0 se pretas)

Os 32 bits de cada bitboard mapeiam diretamente para os 32 elementos do plano.
O vetor final é flatten: shape = (161,)

Política:
  Cada lance é mapeado para um índice: from_sq * 32 + to_sq (0..1023).
  POLICY_SIZE = 1024 (32 × 32 casas possíveis de origem/destino).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from ..engine.position import Position

if TYPE_CHECKING:
    from ..engine.position import Move

INPUT_SIZE = 161    # 5 planos × 32 casas + 1 bit de turno
POLICY_SIZE = 1024  # 32 × 32 pares (from_sq, to_sq)
_BITS = np.array([1 << i for i in range(32)], dtype=np.uint64)


def position_to_tensor(pos: Position) -> torch.Tensor:
    """Converte uma Position em tensor float32 de shape (161,)."""
    arr = _position_to_array(pos)
    return torch.from_numpy(arr)


def positions_to_tensor(positions: list[Position]) -> torch.Tensor:
    """Converte uma lista de posições em tensor de shape (N, 161)."""
    batch = np.stack([_position_to_array(p) for p in positions])
    return torch.from_numpy(batch)


def move_to_idx(move: "Move") -> int:
    """Converte um lance para índice de política (from_sq * 32 + to_sq)."""
    return move.from_sq * 32 + move.to_sq


def moves_to_policy_array(visit_dict: "dict[Move, int]") -> np.ndarray:
    """Converte contagens de visita MCTS para array de política normalizado.

    Args:
        visit_dict: {move: visit_count} retornado pelo MCTS

    Returns:
        np.ndarray shape (POLICY_SIZE,) float32, somando 1.0 nos lances legais.
    """
    arr = np.zeros(POLICY_SIZE, dtype=np.float32)
    total = sum(visit_dict.values())
    if total > 0:
        for move, count in visit_dict.items():
            arr[move_to_idx(move)] += count / total
    return arr


def _position_to_array(pos: Position) -> np.ndarray:
    """Codifica a posição como array float32 de shape (161,)."""
    arr = np.zeros(161, dtype=np.float32)

    # Planos 0-3: bitboards → bits individuais por casa
    for plane_idx, bitboard in enumerate((
        pos.white_men,
        pos.white_kings,
        pos.black_men,
        pos.black_kings,
    )):
        if bitboard:
            for sq in range(32):
                if bitboard & (1 << sq):
                    arr[plane_idx * 32 + sq] = 1.0

    # Plano 4: perspectiva (todas as 32 casas = 1 se vez das brancas)
    if pos.turn_white:
        arr[128:160] = 1.0

    # Feature 160: bit único de turno
    arr[160] = 1.0 if pos.turn_white else 0.0

    return arr
