"""
Arena — compara dois modelos jogando partidas entre si.

Usado após o treinamento para decidir se o novo modelo é melhor que o atual.
O novo modelo é promovido apenas se vencer o atual por margem mínima.

Lógica:
  - N partidas: metade com novo=brancas, metade com novo=pretas
  - Critério de promoção: win_rate >= min_win_rate
  - Empate conta como 0.5 ponto

Uso:
    from dama.training.arena import Arena
    from dama.neural.nn_evaluator import NNEvaluator

    challenger = NNEvaluator.from_checkpoint("checkpoints/model_iter0050.pt")
    champion   = NNEvaluator.from_checkpoint("checkpoints/model_latest.pt")

    arena = Arena(n_games=20, ms_per_move=500, min_win_rate=0.55)
    result = arena.compare(challenger, champion)
    if result.promoted:
        print(f"Novo modelo promovido! {result}")
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ..engine.movegen import generate_moves
from ..engine.position import Position
from ..search.mcts_searcher import MCTSSearcher

logger = logging.getLogger(__name__)


@dataclass
class ArenaResult:
    """Resultado de uma disputa entre dois modelos."""
    wins_challenger: int = 0
    wins_champion: int = 0
    draws: int = 0
    n_games: int = 0
    promoted: bool = False

    @property
    def win_rate(self) -> float:
        """Taxa de vitória do challenger (empate = 0.5)."""
        if self.n_games == 0:
            return 0.0
        points = self.wins_challenger + 0.5 * self.draws
        return points / self.n_games

    def __str__(self) -> str:
        return (
            f"Arena: {self.wins_challenger}W/{self.draws}D/{self.wins_champion}L "
            f"({self.win_rate:.1%}) "
            f"{'→ PROMOVIDO' if self.promoted else '→ mantém campeão'}"
        )


class Arena:
    """Confronta dois avaliadores em partidas de damas.

    Args:
        n_games      : número total de partidas (par recomendado)
        ms_per_move  : tempo MCTS por lance em ms
        c_puct       : constante de exploração PUCT
        min_win_rate : taxa mínima de vitória para promoção
        max_moves    : limite de lances por partida (evita loops)
    """

    def __init__(
        self,
        n_games: int = 20,
        ms_per_move: int = 500,
        c_puct: float = 1.5,
        min_win_rate: float = 0.55,
        max_moves: int = 200,
    ) -> None:
        self.n_games = n_games
        self.ms_per_move = ms_per_move
        self.c_puct = c_puct
        self.min_win_rate = min_win_rate
        self.max_moves = max_moves

    def compare(
        self,
        challenger: Any,
        champion: Any,
        on_game: callable | None = None,
    ) -> ArenaResult:
        """Joga n_games partidas e retorna o resultado.

        Args:
            challenger : novo modelo (Evaluator)
            champion   : modelo atual (Evaluator)
            on_game    : callback chamado após cada partida com dict:
                         {game, total, side, outcome, result}

        Returns:
            ArenaResult com estatísticas e flag de promoção
        """
        result = ArenaResult(n_games=self.n_games)
        half = self.n_games // 2

        # Metade das partidas: challenger=brancas, champion=pretas
        for i in range(half):
            outcome = self._play_game(white_eval=challenger, black_eval=champion)
            self._record(result, outcome, challenger_is_white=True)
            logger.info("Partida %d/%d (challenger=brancas): outcome=%.1f",
                        i + 1, self.n_games, outcome)
            if on_game:
                on_game({"game": i + 1, "total": self.n_games,
                         "side": "brancas", "outcome": outcome,
                         "result": result, "min_win_rate": self.min_win_rate})
            if self._impossible_to_promote(result, i + 1):
                logger.info("Arena: impossível promover após %d partidas — abortando.", i + 1)
                return result

        # Outra metade: challenger=pretas, champion=brancas
        for i in range(self.n_games - half):
            outcome = self._play_game(white_eval=champion, black_eval=challenger)
            self._record(result, outcome, challenger_is_white=False)
            logger.info("Partida %d/%d (challenger=pretas): outcome=%.1f",
                        half + i + 1, self.n_games, outcome)
            if on_game:
                on_game({"game": half + i + 1, "total": self.n_games,
                         "side": "pretas", "outcome": outcome,
                         "result": result, "min_win_rate": self.min_win_rate})
            if self._impossible_to_promote(result, half + i + 1):
                logger.info("Arena: impossível promover após %d partidas — abortando.", half + i + 1)
                return result

        result.promoted = result.win_rate >= self.min_win_rate
        logger.info("%s", result)
        return result

    def _impossible_to_promote(self, result: ArenaResult, played: int) -> bool:
        """Retorna True se matematicamente impossível atingir min_win_rate."""
        pts = result.wins_challenger + 0.5 * result.draws
        remaining = self.n_games - played
        max_pts = pts + remaining
        return (max_pts / self.n_games) < self.min_win_rate

    # ------------------------------------------------------------------
    # Partida entre dois avaliadores
    # ------------------------------------------------------------------

    def _play_game(self, white_eval: Any, black_eval: Any) -> float:
        """Joga uma partida entre dois avaliadores.

        Returns:
            +1.0 = brancas venceram, -1.0 = pretas venceram, 0.0 = empate
        """
        # Cria os searchers uma única vez por partida (evita recriar OpeningBook a cada lance)
        white_searcher = MCTSSearcher(
            evaluator=white_eval,
            c_puct=self.c_puct,
            add_noise=False,
            temperature=0.0,   # torneio: sempre melhor lance
        )
        black_searcher = MCTSSearcher(
            evaluator=black_eval,
            c_puct=self.c_puct,
            add_noise=False,
            temperature=0.0,
        )

        pos = Position.initial()
        move_count = 0

        while True:
            moves = generate_moves(pos)
            if not moves:
                # Quem vai jogar não tem moves → perdeu
                return -1.0 if pos.turn_white else 1.0

            if move_count >= self.max_moves:
                return 0.0

            searcher = white_searcher if pos.turn_white else black_searcher
            move = searcher.search(pos, self.ms_per_move)
            pos = pos.apply_move(move)
            move_count += 1

    # ------------------------------------------------------------------
    # Contagem de pontos
    # ------------------------------------------------------------------

    @staticmethod
    def _record(result: ArenaResult, outcome: float, challenger_is_white: bool) -> None:
        """Atualiza o resultado de acordo com o outcome da partida."""
        if outcome == 0.0:
            result.draws += 1
            return
        challenger_won = (
            (outcome > 0 and challenger_is_white) or
            (outcome < 0 and not challenger_is_white)
        )
        if challenger_won:
            result.wins_challenger += 1
        else:
            result.wins_champion += 1
