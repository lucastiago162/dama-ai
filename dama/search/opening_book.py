"""
Livro de abertura para damas brasileiras.

Mapeia hash Zobrist → Move para as primeiras jogadas.
Baseado na teoria de damas brasileiras (linhas principais conhecidas).

Notação interna: sq 0-31, onde PDN = sq+1.
"""
from __future__ import annotations

from ..engine.position import Move, Position

_START_WM = sum(1 << i for i in range(20, 32))
_START_BM = sum(1 << i for i in range(0, 12))


def _move(fr: int, to: int) -> Move:
    return Move(from_sq=fr, path=(to,), captures=0, promotes=False)


def _apply(pos: Position, fr: int, to: int) -> Position:
    return pos.apply_move(_move(fr, to))


def _build_book() -> dict[int, Move]:
    book: dict[int, Move] = {}

    def rec(pos: Position, line: list[tuple[int, int]]) -> None:
        """Percorre a linha, armazenando a resposta em cada posição."""
        p = pos
        for i, (fr, to) in enumerate(line):
            # Armazena o lance para esta posição (se ainda não há)
            if p._hash not in book:
                book[p._hash] = _move(fr, to)
            p = _apply(p, fr, to)

    S = Position(_START_WM, _START_BM, 0, 0, True)

    # -----------------------------------------------------------------------
    # Linha A: Central Puro
    #   1. 22-18  2. 11-15  3. 23-18  4. 9-13  5. 25-22  6. 5-9  7. 27-23
    # -----------------------------------------------------------------------
    rec(S, [
        (21, 17),   # brancas: 22-18 (PDN)
        (10, 14),   # pretas:  11-15
        (22, 17),   # brancas: 23-18
        (8, 12),    # pretas:  9-13
        (24, 20),   # brancas: 25-21
        (4, 8),     # pretas:  5-9
        (26, 22),   # brancas: 27-23
    ])

    # Variante A2: após 22-18, pretas jogam 12-16 (sq 11→15)
    pA1 = _apply(S, 21, 17)
    pA1_b = pA1   # brancas acabaram de jogar 22-18
    rec(pA1_b, [
        (11, 15),   # pretas: 12-16
        (22, 17),   # brancas: 23-18
        (10, 14),   # pretas: 11-15
        (24, 20),   # brancas: 25-21
        (8, 12),    # pretas: 9-13
    ])

    # Variante A3: após 22-18, pretas jogam 10-14 (sq 9→13)
    rec(pA1_b, [
        (9, 13),    # pretas: 10-14
        (22, 17),   # brancas: 23-18
        (11, 15),   # pretas: 12-16
        (25, 21),   # brancas: 26-22
    ])

    # -----------------------------------------------------------------------
    # Linha B: Cedro (23-18 na abertura)
    #   1. 23-18  2. 11-15  3. 22-17  4. 9-13  5. 25-22
    # -----------------------------------------------------------------------
    # Nota: S já tem A como resposta; Linha B não sobrescreve S.
    # Linha B é acessível se o oponente jogar uma resposta não coberta
    # pela linha A (possível variante). Aqui guardamos continuações.

    pB1 = _apply(S, 22, 17)   # brancas jogaram 23-18
    if pB1._hash not in book:
        book[pB1._hash] = _move(10, 14)   # pretas: 11-15

    pB2 = _apply(pB1, 10, 14)
    rec(pB2, [
        (21, 16),   # brancas: 22-17
        (8, 12),    # pretas: 9-13
        (24, 20),   # brancas: 25-21
        (4, 8),     # pretas: 5-9
    ])

    # -----------------------------------------------------------------------
    # Linha C: Diagonal (22-17)
    #   1. 22-17  2. 11-15  3. 25-22  4. 9-13  5. 23-18
    # -----------------------------------------------------------------------
    pC1 = _apply(S, 21, 16)   # brancas: 22-17
    if pC1._hash not in book:
        book[pC1._hash] = _move(10, 14)   # pretas: 11-15

    pC2 = _apply(pC1, 10, 14)
    rec(pC2, [
        (24, 20),   # brancas: 25-21
        (8, 12),    # pretas: 9-13
        (22, 17),   # brancas: 23-18
        (4, 8),     # pretas: 5-9
        (26, 22),   # brancas: 27-23
    ])

    return book


_BOOK: dict[int, Move] | None = None


def get_book() -> dict[int, Move]:
    global _BOOK
    if _BOOK is None:
        _BOOK = _build_book()
    return _BOOK


class OpeningBook:
    def __init__(self) -> None:
        self._book = get_book()

    def lookup(self, pos: Position) -> Move | None:
        return self._book.get(pos._hash)

    def __len__(self) -> int:
        return len(self._book)
