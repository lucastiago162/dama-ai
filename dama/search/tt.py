"""
Tabela de transposição com hashing Zobrist.
Política de substituição: always-replace (simples e eficaz para ID).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..engine.position import Move

EXACT        = 0
LOWER_BOUND  = 1  # alpha
UPPER_BOUND  = 2  # beta


@dataclass(slots=True)
class TTEntry:
    key:       int
    depth:     int
    score:     int
    flag:      int
    best_move: "Move | None"


class TranspositionTable:
    def __init__(self, size_mb: int = 64) -> None:
        # ~60 bytes por entrada; arredonda para potência de 2
        entry_size = 60
        n = (size_mb * 1024 * 1024) // entry_size
        # Potência de 2 ≤ n
        self._mask = (1 << (n.bit_length() - 1)) - 1
        self._table: list[TTEntry | None] = [None] * (self._mask + 1)

    def probe(self, key: int) -> "TTEntry | None":
        entry = self._table[key & self._mask]
        if entry is not None and entry.key == key:
            return entry
        return None

    def store(
        self, key: int, depth: int, score: int, flag: int, best_move: "Move | None"
    ) -> None:
        idx = key & self._mask
        self._table[idx] = TTEntry(key, depth, score, flag, best_move)

    def clear(self) -> None:
        self._table = [None] * (self._mask + 1)
