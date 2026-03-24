"""
Benchmark do engine: mede nós/segundo na posição inicial.
"""
from __future__ import annotations

import time
import sys
sys.path.insert(0, ".")

from dama.engine.position import Position
from dama.search.alphabeta import Searcher
from dama.search.tt import TranspositionTable


def main() -> None:
    pos = Position.initial()
    tt  = TranspositionTable(size_mb=64)
    s   = Searcher(tt)

    print("Benchmark: buscando profundidade 6 a partir da posição inicial...")
    t0 = time.perf_counter()
    move = s.search(pos, time_limit_ms=10_000)
    elapsed = time.perf_counter() - t0

    print(f"Melhor jogada: {move}")
    print(f"Nós pesquisados: {s._nodes:,}")
    print(f"Tempo: {elapsed:.2f}s")
    print(f"Nós/s: {s._nodes / elapsed:,.0f}")


if __name__ == "__main__":
    main()
