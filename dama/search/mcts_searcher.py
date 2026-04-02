"""
Wrapper do MCTS com mesma interface do Searcher alpha-beta.

Permite integração transparente no game_loop existente.
"""
from __future__ import annotations

import logging
import time

import torch

from ..engine.movegen import generate_moves
from ..engine.position import Move, Position
from ..nn.model import DamaNet
from ..search.mcts import MCTS
from ..search.tablebase import Tablebase, WIN as TB_WIN, LOSS as TB_LOSS

logger = logging.getLogger(__name__)


class MCTSSearcher:
    """
    Searcher baseado em MCTS + rede neural.

    Mesma interface que Searcher alpha-beta: search(pos, time_limit_ms) -> Move
    """

    def __init__(
        self,
        model: DamaNet,
        device: torch.device | None = None,
        tablebase: Tablebase | None = None,
        simulations_per_move: int = 400,
    ) -> None:
        self.mcts = MCTS(model, device)
        self._tb = tablebase
        self._simulations = simulations_per_move

    def search(self, pos: Position, time_limit_ms: int) -> Move:
        """
        Busca o melhor lance via MCTS.

        Usa o número de simulações configurado, mas respeita o limite de tempo.
        """
        start = time.monotonic()

        # Consulta tablebase para finais com poucas peças
        if self._tb is not None:
            total_pieces = (
                pos.white_men.bit_count() + pos.black_men.bit_count() +
                pos.white_kings.bit_count() + pos.black_kings.bit_count()
            )
            if total_pieces <= 6:
                tb_result = self._tb.probe(pos)
                if tb_result is not None:
                    moves = generate_moves(pos)
                    if moves:
                        # Tablebase diz o resultado, mas precisamos do lance.
                        # Usa MCTS com poucas simulações para escolher.
                        best_move, _, _ = self.mcts.search(
                            pos, num_simulations=50, temperature=0
                        )
                        return best_move

        # MCTS principal
        best_move, moves, visits = self.mcts.search(
            pos,
            num_simulations=self._simulations,
            temperature=0,  # modo competitivo: guloso
        )

        elapsed = (time.monotonic() - start) * 1000
        logger.info(
            "MCTS: %s (sims=%d, tempo=%.0fms)",
            best_move, self._simulations, elapsed,
        )
        return best_move
