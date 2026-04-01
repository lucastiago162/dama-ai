"""
Self-play — geração de dados de treinamento por autopartidas.

Cada partida produz uma lista de TrainingExample:
  (posição_codificada, valor_final_perspectiva_brancas)

O valor final é atribuído retroativamente ao resultado da partida:
  +1.0  → brancas venceram
  -1.0  → pretas venceram
   0.0  → empate (por limite de lances ou acordo)

Temperatura:
  Primeiros TEMP_THRESHOLD lances: temperature=1.0 (exploração)
  Lances seguintes             : temperature=0.0 (melhor lance)

Paralelismo:
  run_parallel() usa multiprocessing para aproveitar os 24 cores do Xeon.
  Cada worker é independente — sem estado compartilhado.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Any

from ..engine.movegen import generate_moves
from ..engine.position import Position
from ..neural.encoding import position_to_tensor
from ..neural.nn_evaluator import NNEvaluator
from ..search.mcts_searcher import MCTSSearcher
from .replay_buffer import ReplayBuffer, TrainingExample

logger = logging.getLogger(__name__)

# Lances com temperatura alta (exploração no início da partida)
TEMP_THRESHOLD = 20

# Limite de lances por partida (evita loops infinitos)
MAX_MOVES = 200

# Resultado numérico
WIN  =  1.0
LOSS = -1.0
DRAW =  0.0


@dataclass
class GameResult:
    """Resultado de uma partida de self-play."""
    examples: list[TrainingExample]
    outcome: float        # +1 brancas, -1 pretas, 0 empate
    n_moves: int
    draw_reason: str = ""


def play_one_game(
    evaluator: Any,          # Evaluator (NN ou heurístico)
    ms_per_move: int = 200,
    c_puct: float = 1.5,
) -> GameResult:
    """Joga uma partida completa de self-play e retorna os exemplos.

    Args:
        evaluator   : avaliador de posições (NNEvaluator ou HeuristicEvaluator)
        ms_per_move : tempo por lance em milissegundos
        c_puct      : constante de exploração PUCT
    """
    pos = Position.initial()
    # Lista temporária: (encoded, turn_white) — valor atribuído no final
    history: list[tuple[Any, bool]] = []
    move_count = 0

    while True:
        moves = generate_moves(pos)

        # Fim de jogo: sem movimentos → quem vai jogar perdeu
        if not moves:
            outcome = LOSS if pos.turn_white else WIN
            draw_reason = ""
            break

        # Limite de lances → empate
        if move_count >= MAX_MOVES:
            outcome = DRAW
            draw_reason = f"limite de {MAX_MOVES} lances"
            break

        # Temperatura: alta no início, zero depois
        temperature = 1.0 if move_count < TEMP_THRESHOLD else 0.0

        searcher = MCTSSearcher(
            evaluator=evaluator,
            c_puct=c_puct,
            add_noise=(move_count < TEMP_THRESHOLD),
            temperature=temperature,
        )

        # Registra a posição ANTES do lance
        encoded = position_to_tensor(pos).numpy()
        history.append((encoded, pos.turn_white))

        move = searcher.search(pos, ms_per_move)
        pos = pos.apply_move(move)
        move_count += 1

    # Atribui valores retroativamente
    # outcome está na perspectiva das BRANCAS
    examples = []
    for encoded, turn_white in history:
        examples.append(TrainingExample(
            encoded=encoded,
            value=float(outcome),
            turn_white=turn_white,
        ))

    logger.debug(
        "Partida concluída: %d lances, resultado=%.1f %s",
        move_count, outcome, draw_reason,
    )

    return GameResult(
        examples=examples,
        outcome=outcome,
        n_moves=move_count,
        draw_reason=draw_reason,
    )


def _worker(args: tuple) -> GameResult:
    """Função de worker para multiprocessing."""
    import torch
    # Cada worker usa 1 thread PyTorch — evita contenção entre processos paralelos
    torch.set_num_threads(1)

    checkpoint_path, ms_per_move, c_puct = args
    if checkpoint_path is not None:
        evaluator = NNEvaluator.from_checkpoint(checkpoint_path)
    else:
        from ..search.evaluator import HeuristicEvaluator
        evaluator = HeuristicEvaluator()
    return play_one_game(evaluator, ms_per_move=ms_per_move, c_puct=c_puct)


def run_parallel(
    n_games: int,
    checkpoint_path: str | None,
    buffer: ReplayBuffer,
    n_workers: int | None = None,
    ms_per_move: int = 200,
    c_puct: float = 1.5,
) -> dict:
    """Gera n_games partidas em paralelo e insere os exemplos no buffer.

    Args:
        n_games          : número de partidas a jogar
        checkpoint_path  : caminho do modelo NN (None = usa heurística)
        buffer           : ReplayBuffer onde os exemplos serão inseridos
        n_workers        : número de processos (None = todos os cores)
        ms_per_move      : tempo por lance em ms
        c_puct           : constante de exploração

    Returns:
        dict com estatísticas: n_games, n_examples, wins_white, wins_black, draws
    """
    if n_workers is None:
        n_workers = mp.cpu_count()

    args = [(checkpoint_path, ms_per_move, c_puct)] * n_games

    wins_white = wins_black = draws = 0
    total_examples = 0

    with mp.Pool(processes=n_workers) as pool:
        for result in pool.imap_unordered(_worker, args):
            buffer.add_game(result.examples)
            total_examples += len(result.examples)
            if result.outcome > 0:
                wins_white += 1
            elif result.outcome < 0:
                wins_black += 1
            else:
                draws += 1

    stats = {
        "n_games":      n_games,
        "n_examples":   total_examples,
        "wins_white":   wins_white,
        "wins_black":   wins_black,
        "draws":        draws,
    }
    logger.info(
        "Self-play: %d partidas, %d exemplos | brancas=%d pretas=%d empates=%d",
        n_games, total_examples, wins_white, wins_black, draws,
    )
    return stats


def run_sequential(
    n_games: int,
    evaluator: Any,
    buffer: ReplayBuffer,
    ms_per_move: int = 200,
    c_puct: float = 1.5,
) -> dict:
    """Versão sequencial de run_parallel (útil para testes e debug)."""
    wins_white = wins_black = draws = 0
    total_examples = 0

    for i in range(n_games):
        result = play_one_game(evaluator, ms_per_move=ms_per_move, c_puct=c_puct)
        buffer.add_game(result.examples)
        total_examples += len(result.examples)
        if result.outcome > 0:
            wins_white += 1
        elif result.outcome < 0:
            wins_black += 1
        else:
            draws += 1
        logger.info(
            "Partida %d/%d: %d lances, resultado=%.1f",
            i + 1, n_games, result.n_moves, result.outcome,
        )

    stats = {
        "n_games":    n_games,
        "n_examples": total_examples,
        "wins_white": wins_white,
        "wins_black": wins_black,
        "draws":      draws,
    }
    logger.info(
        "Self-play sequencial: %d partidas, %d exemplos",
        n_games, total_examples,
    )
    return stats
