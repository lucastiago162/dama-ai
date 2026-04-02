"""
Arena: avalia modelos jogando um contra o outro.

Usado para gating (só promove modelo se ganhar > threshold).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from ..engine.movegen import generate_moves
from ..engine.position import Position
from ..nn.model import DamaNet
from ..search.mcts import MCTS

logger = logging.getLogger(__name__)

MAX_MOVES = 200
NO_CAPTURE_DRAW_LIMIT = 40


@dataclass
class ArenaResult:
    """Resultado de uma rodada de arena."""
    wins_a: int
    wins_b: int
    draws: int

    @property
    def total(self) -> int:
        return self.wins_a + self.wins_b + self.draws

    @property
    def win_rate_a(self) -> float:
        if self.total == 0:
            return 0.0
        return self.wins_a / self.total

    @property
    def win_rate_b(self) -> float:
        if self.total == 0:
            return 0.0
        return self.wins_b / self.total


def play_arena_game(
    mcts_white: MCTS,
    mcts_black: MCTS,
    simulations: int = 200,
) -> float:
    """
    Joga uma partida entre dois motores MCTS.

    Returns:
        +1.0 (brancas vencem), -1.0 (pretas vencem), 0.0 (empate)
    """
    pos = Position.initial()
    move_count = 0
    no_capture_count = 0

    while move_count < MAX_MOVES:
        moves = generate_moves(pos)
        if not moves:
            break

        engine = mcts_white if pos.turn_white else mcts_black
        best_move, _, _ = engine.search(
            pos, num_simulations=simulations, temperature=0
        )

        has_capture = bool(best_move.captures)
        pos = pos.apply_move(best_move)
        move_count += 1

        if has_capture:
            no_capture_count = 0
        else:
            no_capture_count += 1

        if pos.is_terminal():
            break
        if no_capture_count >= NO_CAPTURE_DRAW_LIMIT:
            return 0.0

    if pos.is_terminal():
        if not pos.white_pieces:
            return -1.0
        if not pos.black_pieces:
            return 1.0
    if not generate_moves(pos):
        return -1.0 if pos.turn_white else 1.0

    return 0.0


def run_arena(
    model_a: DamaNet,
    model_b: DamaNet,
    num_games: int,
    device: torch.device,
    simulations: int = 200,
) -> ArenaResult:
    """
    Roda arena entre dois modelos.

    Cada modelo joga metade dos jogos como brancas e metade como pretas.
    """
    mcts_a = MCTS(model_a, device)
    mcts_b = MCTS(model_b, device)

    wins_a = 0
    wins_b = 0
    draws = 0

    half = num_games // 2

    for game_idx in range(num_games):
        if game_idx < half:
            # Modelo A = brancas, Modelo B = pretas
            result = play_arena_game(mcts_a, mcts_b, simulations)
            if result > 0:
                wins_a += 1
            elif result < 0:
                wins_b += 1
            else:
                draws += 1
        else:
            # Modelo A = pretas, Modelo B = brancas
            result = play_arena_game(mcts_b, mcts_a, simulations)
            if result > 0:
                wins_b += 1
            elif result < 0:
                wins_a += 1
            else:
                draws += 1

        logger.info(
            "Arena jogo %d/%d: A=%d B=%d D=%d",
            game_idx + 1, num_games, wins_a, wins_b, draws,
        )

    return ArenaResult(wins_a=wins_a, wins_b=wins_b, draws=draws)
