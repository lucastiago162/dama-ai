"""
Self-play — geração de dados de treinamento por autopartidas.

Cada partida produz uma lista de TrainingExample:
  (posição_codificada, value_target, turn_white, policy_target)

Value target (blend MCTS + outcome):
  Em vez de usar apenas o resultado final (+1/-1/0) como alvo de valor,
  misturamos com a estimativa do MCTS na raiz de cada posição:

    value_target = (1 - λ) * mcts_q_white + λ * outcome

  Com λ = config.value_td_lambda (padrão 0.5), o sinal de treinamento
  é muito menos ruidoso — posições do início da partida já recebem um
  alvo mais informativo em vez de herdar cegamente o resultado final.

Policy target:
  Os visit counts do MCTS normalizados: π(a|s) = N(s,a) / Σ N(s,a').
  Convertidos para array denso de shape (POLICY_SIZE,) via move_to_idx.
  O modelo aprende a reproduzir essa distribuição (cross-entropy loss).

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
from ..neural.encoding import position_to_tensor, moves_to_policy_array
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

# Blend MCTS Q + outcome para o value target (padrão, sobrescrito pelo config)
DEFAULT_TD_LAMBDA = 0.5


@dataclass
class GameResult:
    """Resultado de uma partida de self-play."""
    examples: list[TrainingExample]
    outcome: float        # +1 brancas, -1 pretas, 0 empate
    n_moves: int
    draw_reason: str = ""


def play_one_game(
    evaluator: Any,
    ms_per_move: int = 200,
    c_puct: float = 1.5,
    td_lambda: float = DEFAULT_TD_LAMBDA,
) -> GameResult:
    """Joga uma partida completa de self-play e retorna os exemplos.

    Args:
        evaluator   : avaliador de posições (NNEvaluator ou HeuristicEvaluator)
        ms_per_move : tempo por lance em milissegundos
        c_puct      : constante de exploração PUCT
        td_lambda   : peso do outcome final no blend (0=só MCTS Q, 1=só outcome)
    """
    pos = Position.initial()
    # Lista temporária por posição: (encoded, turn_white, mcts_value_white, policy_arr)
    history: list[tuple[Any, bool, float, Any]] = []
    move_count = 0

    # Cria os dois searchers uma vez por partida (evita recriar OpeningBook a cada lance)
    searcher_explore = MCTSSearcher(
        evaluator=evaluator,
        c_puct=c_puct,
        add_noise=True,
        temperature=1.0,
    )
    searcher_exploit = MCTSSearcher(
        evaluator=evaluator,
        c_puct=c_puct,
        add_noise=False,
        temperature=0.0,
    )

    while True:
        moves = generate_moves(pos)

        if not moves:
            outcome = LOSS if pos.turn_white else WIN
            draw_reason = ""
            break

        if move_count >= MAX_MOVES:
            outcome = DRAW
            draw_reason = f"limite de {MAX_MOVES} lances"
            break

        searcher = searcher_explore if move_count < TEMP_THRESHOLD else searcher_exploit

        encoded = position_to_tensor(pos).numpy()
        turn_white = pos.turn_white

        # search_and_stats retorna (move, policy_dict, mcts_value_white)
        move, policy_dict, mcts_value_white = searcher.search_and_stats(pos, ms_per_move)

        # Converte distribuição de visitas para array denso (POLICY_SIZE,)
        policy_arr = moves_to_policy_array(
            {m: int(round(p * 1000)) for m, p in policy_dict.items()}
        )

        history.append((encoded, turn_white, mcts_value_white, policy_arr))
        pos = pos.apply_move(move)
        move_count += 1

    # Atribui value targets misturando MCTS Q com outcome final
    examples = []
    for encoded, turn_white, mcts_value_white, policy_arr in history:
        blended_value = (1.0 - td_lambda) * mcts_value_white + td_lambda * float(outcome)
        blended_value = max(-1.0, min(1.0, blended_value))
        examples.append(TrainingExample(
            encoded=encoded,
            value=blended_value,
            turn_white=turn_white,
            policy=policy_arr,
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
    torch.set_num_threads(1)

    checkpoint_path, ms_per_move, c_puct, td_lambda = args
    if checkpoint_path is not None:
        evaluator = NNEvaluator.from_checkpoint(checkpoint_path)
    else:
        from ..search.evaluator import HeuristicEvaluator
        evaluator = HeuristicEvaluator()
    return play_one_game(
        evaluator,
        ms_per_move=ms_per_move,
        c_puct=c_puct,
        td_lambda=td_lambda,
    )


def run_parallel(
    n_games: int,
    checkpoint_path: str | None,
    buffer: ReplayBuffer,
    n_workers: int | None = None,
    ms_per_move: int = 200,
    c_puct: float = 1.5,
    td_lambda: float = DEFAULT_TD_LAMBDA,
) -> dict:
    """Gera n_games partidas em paralelo e insere os exemplos no buffer."""
    if n_workers is None:
        n_workers = mp.cpu_count()

    args = [(checkpoint_path, ms_per_move, c_puct, td_lambda)] * n_games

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
    td_lambda: float = DEFAULT_TD_LAMBDA,
) -> dict:
    """Versão sequencial de run_parallel (útil para testes e debug)."""
    wins_white = wins_black = draws = 0
    total_examples = 0

    for i in range(n_games):
        result = play_one_game(
            evaluator,
            ms_per_move=ms_per_move,
            c_puct=c_puct,
            td_lambda=td_lambda,
        )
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
