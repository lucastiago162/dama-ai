"""
Busca Negamax com Alpha-Beta, Iterative Deepening, Tabela de Transposição,
Killer Moves, Late Move Reductions, PVS, Null Move Pruning e Futility Pruning.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..engine.movegen import generate_moves
from ..engine.position import Move, Position
from .evaluate import _WHITE_PST, _BLACK_PST, SUPER_CENTER_MASK
from .evaluator import Evaluator, HeuristicEvaluator
from .opening_book import OpeningBook
from .tablebase import Tablebase, WIN as TB_WIN, LOSS as TB_LOSS, DRAW as TB_DRAW
from .timer import Timer
from .tt import EXACT, LOWER_BOUND, UPPER_BOUND, TranspositionTable

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

MAX_DEPTH = 32
INF = 1_000_000

_TIMEOUT = "timeout"  # sentinela

# Futility margins por profundidade (depth 1 e 2)
_FUTILITY_MARGIN = {1: 120, 2: 300}

# Null Move Pruning: redução
_NMP_R_DEEP  = 3   # depth >= 6
_NMP_R_LIGHT = 2   # depth < 6
_NMP_MIN_PIECES = 8  # não faz null move com poucas peças (risco de zugzwang)


class SearchTimeout(Exception):
    pass


class Searcher:
    def __init__(
        self,
        tt: TranspositionTable,
        tablebase: Tablebase | None = None,
        evaluator: Evaluator | None = None,
    ) -> None:
        self.tt = tt
        self._killers: list[list[Move | None]] = [[None, None] for _ in range(MAX_DEPTH + 1)]
        self._history: dict[tuple[int, int], int] = {}
        self._nodes = 0
        self._book = OpeningBook()
        self._tb: Tablebase | None = tablebase
        self._evaluator: Evaluator = evaluator if evaluator is not None else HeuristicEvaluator()

    def search(self, pos: Position, time_limit_ms: int) -> Move:
        """Iterative deepening com Aspiration Windows e controle de tempo."""
        # Consulta livro de abertura primeiro (resposta instantânea)
        book_move = self._book.lookup(pos)
        if book_move is not None:
            legal = generate_moves(pos)
            if book_move in legal:
                logger.info("Livro de abertura: %s", book_move)
                return book_move
            else:
                logger.warning(
                    "Lance do livro %s não é legal nesta posição (hash=%d) — ignorando",
                    book_move, pos._hash,
                )
        # Extensão de tempo no endgame
        total_pieces = (
            pos.white_men.bit_count() + pos.black_men.bit_count() +
            pos.white_kings.bit_count() + pos.black_kings.bit_count()
        )
        if total_pieces <= 6:
            time_limit_ms = int(time_limit_ms * 2.0)
        elif total_pieces <= 10:
            time_limit_ms = int(time_limit_ms * 1.5)

        # Zera contadores por busca (log correto por jogada)
        self._nodes = 0
        # Decai o histórico entre buscas para evitar contaminação acumulativa
        if self._history:
            self._history = {k: v // 2 for k, v in self._history.items() if v > 1}

        timer = Timer(time_limit_ms)
        best_move: Move | None = None
        prev_score: int = 0

        # Fallback: primeiro movimento legal
        moves = generate_moves(pos)
        if not moves:
            raise ValueError("Sem movimentos legais")
        best_move = moves[0]

        for depth in range(1, MAX_DEPTH + 1):
            if not timer.can_start_next_depth():
                break
            try:
                if depth >= 4:
                    # Aspiration Windows
                    delta = 50
                    asp_alpha = prev_score - delta
                    asp_beta  = prev_score + delta
                    while True:
                        score, move = self._root(pos, depth, timer, asp_alpha, asp_beta)
                        if score <= asp_alpha:
                            asp_alpha = max(-INF, asp_alpha - delta)
                            delta *= 2
                        elif score >= asp_beta:
                            asp_beta = min(INF, asp_beta + delta)
                            delta *= 2
                        else:
                            break
                else:
                    score, move = self._root(pos, depth, timer, -INF, INF)

                if move is not None:
                    best_move = move
                    prev_score = score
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

    def _root(
        self, pos: Position, depth: int, timer: Timer, alpha: int, beta: int
    ) -> tuple[int, Move | None]:
        best_move: Move | None = None
        moves = self._order_moves(generate_moves(pos), pos, 0)

        for idx, move in enumerate(moves):
            child = pos.apply_move(move)
            if idx == 0:
                score = -self._negamax(child, depth - 1, -beta, -alpha, 1, timer)
            else:
                # PVS: null window para moves não-PV
                score = -self._negamax(child, depth - 1, -alpha - 1, -alpha, 1, timer)
                if alpha < score < beta:
                    score = -self._negamax(child, depth - 1, -beta, -alpha, 1, timer)

            if score > alpha:
                alpha = score
                best_move = move
            if alpha >= beta:
                break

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

        # Sonda tablebase de finais (resposta perfeita para damas com poucas peças)
        if self._tb is not None:
            tb_result = self._tb.probe(pos)
            if tb_result is not None:
                if tb_result == TB_WIN:
                    return INF - ply    # vitória garantida: pontuação alta
                if tb_result == TB_LOSS:
                    return -INF + ply   # derrota garantida: pontuação baixa
                # DRAW: retorna 0 (empate)
                return 0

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
            score = -INF + ply
            return score

        moves = generate_moves(pos)
        if not moves:
            return -INF + ply

        if depth == 0:
            return self._quiesce(pos, alpha, beta, ply, timer)

        total_pieces = (
            pos.white_men.bit_count() + pos.black_men.bit_count() +
            pos.white_kings.bit_count() + pos.black_kings.bit_count()
        )
        has_captures = any(m.captures for m in moves)

        # ---- Null Move Pruning ----
        # Não aplica em: posição com capturas obrigatórias, poucas peças (zugzwang),
        # nó na variação PV (beta - alpha > 1 não é critério aqui — omitimos para simplicidade)
        if (depth >= 3
                and not has_captures
                and total_pieces > _NMP_MIN_PIECES
                and beta < INF - 100):
            R = _NMP_R_DEEP if depth >= 6 else _NMP_R_LIGHT
            null_pos = Position(
                pos.white_men, pos.black_men,
                pos.white_kings, pos.black_kings,
                not pos.turn_white,   # passa a vez
            )
            null_score = -self._negamax(null_pos, depth - 1 - R, -beta, -beta + 1, ply + 1, timer)
            if null_score >= beta:
                return beta  # refutação — o adversário não consegue melhorar

        # ---- Futility Pruning ----
        if depth <= 2 and not has_captures:
            raw = self._evaluator.evaluate(pos)
            static_eval = raw if pos.turn_white else -raw
            margin = _FUTILITY_MARGIN.get(depth, 0)
            if static_eval + margin <= alpha:
                # Avalia apenas capturas/promoções via quiesce
                return self._quiesce(pos, alpha, beta, ply, timer)

        ordered = self._order_moves(moves, pos, ply, tt_move)

        best_score = -INF
        best_move_: Move | None = None
        flag = UPPER_BOUND

        for move_idx, move in enumerate(ordered):
            child = pos.apply_move(move)
            is_quiet = not move.captures and not move.promotes

            if move_idx == 0:
                score = -self._negamax(child, depth - 1, -beta, -alpha, ply + 1, timer)
            else:
                # LMR: reduz profundidade para moves quietos tardios
                if move_idx >= 3 and depth >= 3 and is_quiet:
                    reduction = 2 if move_idx >= 8 else 1
                    score = -self._negamax(child, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, timer)
                    if score <= alpha:
                        # Confirma que o move é ruim — ainda atualiza best_score
                        # mas não atualiza alpha nem entra no cutoff
                        if score > best_score:
                            best_score = score
                            best_move_ = move
                        continue
                    # Falhou high na busca reduzida — refaz com profundidade completa
                    score = -self._negamax(child, depth - 1, -alpha - 1, -alpha, ply + 1, timer)
                else:
                    # PVS null window para moves não-LMR
                    score = -self._negamax(child, depth - 1, -alpha - 1, -alpha, ply + 1, timer)

                # Se null window falhou high, refaz com janela completa
                if alpha < score < beta:
                    score = -self._negamax(child, depth - 1, -beta, -alpha, ply + 1, timer)

            if score > best_score:
                best_score  = score
                best_move_  = move
            if score > alpha:
                alpha = score
                flag = EXACT
            if alpha >= beta:
                self._update_killers(move, ply)
                if is_quiet:
                    key_h = (move.from_sq, move.to_sq)
                    self._history[key_h] = self._history.get(key_h, 0) + depth * depth
                flag = LOWER_BOUND
                break

        self.tt.store(key, depth, best_score, flag, best_move_)
        return best_score

    def _quiesce(
        self, pos: Position, alpha: int, beta: int, ply: int, timer: Timer
    ) -> int:
        """Busca de quietude: continua até não haver capturas."""
        if timer.is_expired():
            raise SearchTimeout

        raw = self._evaluator.evaluate(pos)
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
        pst = _WHITE_PST if pos.turn_white else _BLACK_PST

        def key(m: Move) -> int:
            if tt_move and m == tt_move:
                return -1_000_000
            if m.captures:
                return -100_000 - m.captures.bit_count() * 1000
            if m.promotes:
                return -75_000
            killers = self._killers[min(ply, MAX_DEPTH)]
            if m in killers:
                return -50_000
            # Ordena moves quietos pelo valor PST do destino + super-centro + histórico.
            # Isso prioriza lances para o centro na abertura e meio-jogo.
            dest = m.path[-1]
            pst_val = pst[dest]
            if (1 << dest) & SUPER_CENTER_MASK:
                pst_val += 12
            h = self._history.get((m.from_sq, m.to_sq), 0)
            return -(h + pst_val)

        return sorted(moves, key=key)

    def _update_killers(self, move: Move, ply: int) -> None:
        if move.captures:
            return
        slot = min(ply, MAX_DEPTH)
        killers = self._killers[slot]
        if move != killers[0]:
            killers[1] = killers[0]
            killers[0] = move
