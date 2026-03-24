"""
Busca Negamax com Alpha-Beta, Iterative Deepening, Tabela de Transposição,
Killer Moves e Late Move Reductions.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..engine.movegen import generate_moves
from ..engine.position import Move, Position
from .evaluate import evaluate
from .timer import Timer
from .tt import EXACT, LOWER_BOUND, UPPER_BOUND, TranspositionTable

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

MAX_DEPTH = 32
INF = 1_000_000

_TIMEOUT = "timeout"  # sentinela


class SearchTimeout(Exception):
    pass


class Searcher:
    def __init__(self, tt: TranspositionTable) -> None:
        self.tt = tt
        self._killers: list[list[Move | None]] = [[None, None] for _ in range(MAX_DEPTH + 1)]
        self._history: dict[tuple[int, int], int] = {}
        self._nodes = 0

    def search(self, pos: Position, time_limit_ms: int) -> Move:
        """Iterative deepening com controle de tempo."""
        timer = Timer(time_limit_ms)
        best_move: Move | None = None

        # Fallback: primeiro movimento legal
        moves = generate_moves(pos)
        if not moves:
            raise ValueError("Sem movimentos legais")
        best_move = moves[0]

        for depth in range(1, MAX_DEPTH + 1):
            if not timer.can_start_next_depth():
                break
            try:
                score, move = self._root(pos, depth, timer)
                if move is not None:
                    best_move = move
                    logger.debug(
                        "depth=%d score=%d move=%s nodes=%d time=%.0fms",
                        depth, score, move, self._nodes, timer.elapsed_ms(),
                    )
            except SearchTimeout:
                break

        logger.info(
            "Melhor jogada: %s (tempo=%.0fms)", best_move, timer.elapsed_ms()
        )
        return best_move  # type: ignore[return-value]

    def _root(self, pos: Position, depth: int, timer: Timer) -> tuple[int, Move | None]:
        alpha = -INF
        beta  = +INF
        best_move: Move | None = None
        moves = self._order_moves(generate_moves(pos), pos, 0)

        for move in moves:
            child = pos.apply_move(move)
            score = -self._negamax(child, depth - 1, -beta, -alpha, 1, timer)
            if score > alpha:
                alpha = score
                best_move = move

        return alpha, best_move

    def _negamax(
        self,
        pos: Position,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        timer: Timer,
    ) -> int:
        if timer.is_expired():
            raise SearchTimeout

        self._nodes += 1

        # Verifica TT
        key = pos._hash
        tt_entry = self.tt.probe(key)
        tt_move: Move | None = None
        if tt_entry is not None and tt_entry.depth >= depth:
            tt_move = tt_entry.best_move
            if tt_entry.flag == EXACT:
                return tt_entry.score
            elif tt_entry.flag == LOWER_BOUND:
                alpha = max(alpha, tt_entry.score)
            elif tt_entry.flag == UPPER_BOUND:
                beta = min(beta, tt_entry.score)
            if alpha >= beta:
                return tt_entry.score

        # Terminal ou profundidade zero
        if pos.is_terminal():
            score = -INF + ply  # quem não tem peças perdeu; penaliza pela profundidade
            return score

        moves = generate_moves(pos)
        if not moves:
            return -INF + ply

        if depth == 0:
            return self._quiesce(pos, alpha, beta, ply, timer)

        ordered = self._order_moves(moves, pos, ply, tt_move)

        best_score = -INF
        best_move: Move | None = None
        flag = UPPER_BOUND
        move_idx = 0

        for move in ordered:
            child = pos.apply_move(move)

            # Late Move Reductions
            if (
                move_idx >= 4
                and depth >= 3
                and not move.captures
                and not move.promotes
            ):
                score = -self._negamax(child, depth - 2, -alpha - 1, -alpha, ply + 1, timer)
                if score <= alpha:
                    move_idx += 1
                    continue
                score = -self._negamax(child, depth - 1, -beta, -alpha, ply + 1, timer)
            else:
                score = -self._negamax(child, depth - 1, -beta, -alpha, ply + 1, timer)

            if score > best_score:
                best_score = score
                best_move  = move
            if score > alpha:
                alpha = score
                flag = EXACT
            if alpha >= beta:
                # Beta cutoff — atualiza killers e history
                self._update_killers(move, ply)
                if not move.captures:
                    key_h = (move.from_sq, move.to_sq)
                    self._history[key_h] = self._history.get(key_h, 0) + depth * depth
                flag = LOWER_BOUND
                break
            move_idx += 1

        self.tt.store(key, depth, best_score, flag, best_move)
        return best_score

    def _quiesce(
        self, pos: Position, alpha: int, beta: int, ply: int, timer: Timer
    ) -> int:
        """Busca de quietude: continua até não haver capturas."""
        if timer.is_expired():
            raise SearchTimeout

        # Avalia do ponto de vista do jogador atual (negamax: brancas se turn_white)
        raw = evaluate(pos)
        score = raw if pos.turn_white else -raw

        if score >= beta:
            return beta
        if score > alpha:
            alpha = score

        moves = generate_moves(pos)
        captures = [m for m in moves if m.captures]
        if not captures:
            return alpha

        for move in captures:
            child = pos.apply_move(move)
            s = -self._quiesce(child, -beta, -alpha, ply + 1, timer)
            if s >= beta:
                return beta
            if s > alpha:
                alpha = s
        return alpha

    # ------------------------------------------------------------------
    # Ordenação de movimentos
    # ------------------------------------------------------------------

    def _order_moves(
        self,
        moves: list[Move],
        pos: Position,
        ply: int,
        tt_move: Move | None = None,
    ) -> list[Move]:
        def key(m: Move) -> int:
            if tt_move and m == tt_move:
                return -1_000_000
            if m.captures:
                return -100_000 - bin(m.captures).count("1") * 1000
            killers = self._killers[min(ply, MAX_DEPTH)]
            if m in killers:
                return -50_000
            h = self._history.get((m.from_sq, m.to_sq), 0)
            return -h

        return sorted(moves, key=key)

    def _update_killers(self, move: Move, ply: int) -> None:
        if move.captures:
            return
        slot = min(ply, MAX_DEPTH)
        killers = self._killers[slot]
        if move != killers[0]:
            killers[1] = killers[0]
            killers[0] = move
