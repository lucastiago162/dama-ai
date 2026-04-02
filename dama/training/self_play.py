"""
Geração de dados via self-play.

O modelo joga contra si mesmo usando MCTS, gerando exemplos de treino:
  (position_tensor, policy_target, value_target)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

from ..engine.movegen import generate_moves
from ..engine.position import Position
from ..nn.encoding import position_to_array, moves_to_policy_target
from ..nn.model import DamaNet
from ..search.mcts import MCTS

logger = logging.getLogger(__name__)

# Limite de lances para evitar jogos infinitos
MAX_MOVES_PER_GAME = 200

# Limite de lances sem captura para empate (regra dos 40 lances = 20 por lado)
NO_CAPTURE_DRAW_LIMIT = 40


@dataclass
class TrainingExample:
    """Um exemplo de treino gerado pelo self-play."""
    position_array: np.ndarray     # (6, 8, 8)
    policy_target: np.ndarray      # (1024,)
    value_target: float            # +1 (vitória brancas), -1 (vitória pretas), 0 (empate)


def play_game(
    model: DamaNet,
    device: torch.device,
    mcts_simulations: int = 200,
    temperature_moves: int = 15,
) -> list[TrainingExample]:
    """
    Joga uma partida completa de self-play.

    Args:
        model: rede neural para avaliação
        device: dispositivo (cpu/cuda)
        mcts_simulations: simulações por lance
        temperature_moves: primeiros N lances usam temperatura alta (exploração)

    Returns:
        Lista de TrainingExamples com value_target preenchido pelo resultado final.
    """
    mcts_engine = MCTS(model, device)
    pos = Position.initial()
    examples: list[TrainingExample] = []
    move_count = 0
    no_capture_count = 0

    while move_count < MAX_MOVES_PER_GAME:
        moves = generate_moves(pos)
        if not moves:
            # Sem lances legais: jogador atual perde
            break

        # Temperatura: alta nos primeiros lances (exploração), baixa depois
        temp = 1.0 if move_count < temperature_moves else 0.1

        # MCTS
        best_move, all_moves, visit_counts = mcts_engine.search(
            pos,
            num_simulations=mcts_simulations,
            add_noise=True,  # Dirichlet na raiz para exploração
            temperature=temp,
        )

        # Salva exemplo (value_target será preenchido depois)
        examples.append(TrainingExample(
            position_array=position_to_array(pos),
            policy_target=moves_to_policy_target(all_moves, visit_counts),
            value_target=0.0,
        ))

        # Executa o lance
        has_capture = bool(best_move.captures)
        pos = pos.apply_move(best_move)
        move_count += 1

        # Conta lances sem captura para empate
        if has_capture:
            no_capture_count = 0
        else:
            no_capture_count += 1

        # Verifica terminal
        if pos.is_terminal():
            break

        # Regra de empate: 40 lances sem captura
        if no_capture_count >= NO_CAPTURE_DRAW_LIMIT:
            logger.debug("Empate por %d lances sem captura", NO_CAPTURE_DRAW_LIMIT)
            break

    # Determina resultado
    if pos.is_terminal():
        if not pos.white_pieces:
            result = -1.0  # Pretas venceram
        elif not pos.black_pieces:
            result = 1.0   # Brancas venceram
        else:
            result = 0.0
    elif not generate_moves(pos):
        # Sem lances = jogador atual perde
        result = -1.0 if pos.turn_white else 1.0
    else:
        result = 0.0  # Empate (limite de lances ou sem captura)

    # Preenche value_target: do ponto de vista das brancas
    for ex in examples:
        ex.value_target = result

    logger.debug(
        "Self-play: %d lances, resultado=%.0f",
        move_count, result,
    )

    return examples
