"""
Codificação de posições de damas para entrada da rede neural.

Converte a representação bitboard (32 bits) em tensores 6x8x8.
"""
from __future__ import annotations

import numpy as np

from ..engine.position import Position, Move
from ..engine.movegen import generate_moves

# Mapeamento: índice de casa (0-31) -> (linha, coluna) no tabuleiro 8x8
_SQ_TO_RC: list[tuple[int, int]] = []
for _sq in range(32):
    _row = _sq // 4
    _col = _sq % 4 * 2 + (1 if _row % 2 == 0 else 0)
    _SQ_TO_RC.append((_row, _col))

# Número de planos de entrada
NUM_INPUT_PLANES = 6
# Tamanho do espaço de ações: (from_sq, to_sq) = 32 * 32 = 1024
ACTION_SPACE_SIZE = 32 * 32


def position_to_array(pos: Position) -> np.ndarray:
    """
    Converte Position em array numpy (6, 8, 8) float32.

    Planos:
      0: peões brancos
      1: peões pretos
      2: damas brancas
      3: damas pretas
      4: turno (1.0 se brancas, 0.0 se pretas)
      5: constante 1.0
    """
    planes = np.zeros((6, 8, 8), dtype=np.float32)

    for sq in range(32):
        r, c = _SQ_TO_RC[sq]
        bit = 1 << sq
        if pos.white_men & bit:
            planes[0, r, c] = 1.0
        if pos.black_men & bit:
            planes[1, r, c] = 1.0
        if pos.white_kings & bit:
            planes[2, r, c] = 1.0
        if pos.black_kings & bit:
            planes[3, r, c] = 1.0

    if pos.turn_white:
        planes[4, :, :] = 1.0
    planes[5, :, :] = 1.0

    return planes


def move_to_action_index(move: Move) -> int:
    """Converte Move em índice no espaço de ações (0-1023)."""
    return move.from_sq * 32 + move.to_sq


def action_index_to_from_to(idx: int) -> tuple[int, int]:
    """Converte índice de ação em (from_sq, to_sq)."""
    return idx // 32, idx % 32


def moves_to_policy_target(
    moves: list[Move],
    visit_counts: list[int],
) -> np.ndarray:
    """
    Converte lances + contagem de visitas do MCTS em vetor de política (1024,).

    Normaliza as visitas para somar 1.0.
    """
    policy = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
    total = sum(visit_counts)
    if total == 0:
        return policy
    for move, count in zip(moves, visit_counts):
        idx = move_to_action_index(move)
        policy[idx] = count / total
    return policy


def legal_moves_mask(pos: Position) -> np.ndarray:
    """Retorna máscara binária (1024,) com 1.0 nos lances legais."""
    mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
    for move in generate_moves(pos):
        idx = move_to_action_index(move)
        mask[idx] = 1.0
    return mask
