"""
Tabela de finais (Endgame Tablebase) para damas brasileiras.

Implementa retrograde analysis para posições com poucas peças.
Resultado: WIN / LOSS / DRAW do ponto de vista do jogador da vez.

Algoritmo:
1. Enumera todas as posições com ≤ max_kings damas (sem peões).
2. Identifica posições terminais e vitórias imediatas.
3. Backward-propagation via fila BFS:
   - Posição que pode mover para LOSS → WIN
   - Posição onde TODOS os lances levam a WIN → LOSS
4. Posições não resolvidas → DRAW.

Uso:
    tb = Tablebase()
    if not tb.load(path):
        tb.build()
        tb.save(path)
    result = tb.probe(pos)   # WIN / LOSS / DRAW / None
"""
from __future__ import annotations

import logging
import os
import pickle
from collections import defaultdict, deque
from itertools import combinations
from typing import Optional

from ..engine.movegen import generate_moves
from ..engine.position import Position

logger = logging.getLogger(__name__)

WIN  = 1
LOSS = 2
DRAW = 3

# Caminho padrão do arquivo de tablebase (ao lado deste módulo)
_DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "endgame.tb")


class Tablebase:
    """Tabela de finais retrograde para posições damas-apenas."""

    def __init__(self) -> None:
        self._table: dict[int, int] = {}   # Zobrist hash → WIN/LOSS/DRAW
        self._max_kings = 0

    # ------------------------------------------------------------------
    # Interface pública
    # ------------------------------------------------------------------

    def probe(self, pos: Position) -> Optional[int]:
        """
        Retorna WIN/LOSS/DRAW do ponto de vista do jogador da vez, ou None
        se a posição não estiver na tabela (não-damas ou peças demais).
        """
        if pos.white_men or pos.black_men:
            return None   # só cobre finais de damas
        total = pos.white_kings.bit_count() + pos.black_kings.bit_count()
        if total > self._max_kings:
            return None
        return self._table.get(pos._hash)

    def __len__(self) -> int:
        return len(self._table)

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------

    def save(self, path: str = _DEFAULT_PATH) -> None:
        data = {"max_kings": self._max_kings, "table": self._table}
        with open(path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Tablebase salva: %s (%d entradas)", path, len(self._table))

    def load(self, path: str = _DEFAULT_PATH) -> bool:
        if not os.path.exists(path):
            return False
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            self._table    = data["table"]
            self._max_kings = data["max_kings"]
            logger.info(
                "Tablebase carregada: %s (%d entradas, max_kings=%d)",
                path, len(self._table), self._max_kings,
            )
            return True
        except Exception as exc:
            logger.warning("Falha ao carregar tablebase: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Geração retrograde
    # ------------------------------------------------------------------

    def build(self, max_kings: int = 6) -> None:
        """
        Gera a tablebase retrograde para finais de damas com até max_kings
        damas totais (sem peões).

        max_kings=4 → ~1M posições, ~30-60s
        max_kings=5 → ~13M posições, ~5-10 min (recomendado salvar em disco)
        max_kings=6 → ~100M posições, muitas horas (muito grande para Python puro)
        """
        self._max_kings = max_kings
        logger.info("Gerando tablebase retrograde (max_kings=%d)...", max_kings)

        all_squares = list(range(32))

        # --- Fase 1: Enumerar todas as posições ---
        positions: dict[int, Position] = {}

        for total in range(2, max_kings + 1):
            for nw in range(1, total):
                nb = total - nw
                for w_sqs in combinations(all_squares, nw):
                    wk = sum(1 << s for s in w_sqs)
                    remaining = [s for s in all_squares if s not in set(w_sqs)]
                    for b_sqs in combinations(remaining, nb):
                        bk = sum(1 << s for s in b_sqs)
                        for turn in (True, False):
                            pos = Position(0, 0, wk, bk, turn)
                            positions[pos._hash] = pos

        logger.info("Fase 1 concluída: %d posições enumeradas", len(positions))

        # --- Fase 2: Gerar sucessores e predecessores ---
        successors:    dict[int, list[int]] = {}    # hash → [child hashes]
        predecessor:   dict[int, list[int]] = defaultdict(list)
        result:        dict[int, int]       = {}
        remaining_nonwin: dict[int, int]    = {}    # contagem de sucs não-WIN

        queue: deque[int] = deque()

        for h, pos in positions.items():
            moves = generate_moves(pos)

            if not moves:
                # Sem lances: LOSS para o jogador da vez
                result[h] = LOSS
                successors[h] = []
                remaining_nonwin[h] = 0
                queue.append(h)
                continue

            pos_succs: list[int] = []
            immediate_win = False

            for m in moves:
                child = pos.apply_move(m)
                if child.is_terminal():
                    # Capturou todas as peças adversárias → WIN instantâneo
                    immediate_win = True
                else:
                    ch = child._hash
                    if ch in positions:
                        pos_succs.append(ch)
                        predecessor[ch].append(h)

            successors[h] = pos_succs
            remaining_nonwin[h] = len(pos_succs)

            if immediate_win:
                result[h] = WIN
                queue.append(h)

        logger.info(
            "Fase 2 concluída: fila inicial=%d (WIN+LOSS imediatos)", len(queue)
        )

        # --- Fase 3: Retrograde BFS ---
        resolved: set[int] = set(result)

        while queue:
            h = queue.popleft()
            res = result[h]

            for pred_h in predecessor.get(h, ()):
                if pred_h in resolved:
                    continue

                if res == LOSS:
                    # predecessor pode mover para LOSS → predecessor é WIN
                    result[pred_h] = WIN
                    resolved.add(pred_h)
                    queue.append(pred_h)

                elif res == WIN:
                    # um successor de predecessor foi marcado WIN
                    remaining_nonwin[pred_h] -= 1
                    if remaining_nonwin[pred_h] <= 0:
                        # Todos os successors são WIN → predecessor é LOSS
                        result[pred_h] = LOSS
                        resolved.add(pred_h)
                        queue.append(pred_h)

        # --- Fase 4: Posições não resolvidas = DRAW ---
        for h in positions:
            if h not in result:
                result[h] = DRAW

        self._table = result

        n_win  = sum(1 for v in result.values() if v == WIN)
        n_loss = sum(1 for v in result.values() if v == LOSS)
        n_draw = sum(1 for v in result.values() if v == DRAW)
        logger.info(
            "Tablebase concluída: total=%d  WIN=%d  LOSS=%d  DRAW=%d",
            len(result), n_win, n_loss, n_draw,
        )


# ------------------------------------------------------------------
# Singleton global para uso pelo Searcher
# ------------------------------------------------------------------
_TABLEBASE: Tablebase | None = None


def get_tablebase(path: str = _DEFAULT_PATH, max_kings: int = 6) -> Tablebase:
    """
    Retorna a tablebase global. Se o arquivo existir, carrega do disco.
    Caso contrário, gera e salva. Geração é feita apenas uma vez.
    """
    global _TABLEBASE
    if _TABLEBASE is not None:
        return _TABLEBASE

    tb = Tablebase()
    if tb.load(path):
        _TABLEBASE = tb
        return _TABLEBASE

    logger.info(
        "Tablebase não encontrada em %s. Gerando (max_kings=%d)...", path, max_kings
    )
    tb.build(max_kings=max_kings)
    try:
        tb.save(path)
    except OSError as e:
        logger.warning("Não foi possível salvar tablebase: %s", e)

    _TABLEBASE = tb
    return _TABLEBASE
