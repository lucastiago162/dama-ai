"""
Posição imutável do jogo de damas.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .bitboard import (
    compute_hash, WHITE_PROMOTION_MASK, BLACK_PROMOTION_MASK,
    FULL_BOARD,
)

if TYPE_CHECKING:
    from .movegen import Move


@dataclass(frozen=True, slots=True)
class Move:
    """
    Representa uma jogada (simples ou captura múltipla).

    from_sq   : casa de origem (0-31)
    path      : sequência de casas percorridas (inclui destino final)
    captures  : bitmask das peças capturadas
    promotes  : True se a peça se torna dama ao final da jogada
    """
    from_sq: int
    path: tuple[int, ...]
    captures: int
    promotes: bool

    @property
    def to_sq(self) -> int:
        return self.path[-1]

    def __repr__(self) -> str:
        dirs = "x" if self.captures else "-"
        squares = [self.from_sq + 1] + [s + 1 for s in self.path]
        return dirs.join(str(s) for s in squares)


@dataclass(frozen=True, slots=True)
class Position:
    """
    Estado completo do tabuleiro.

    Convenção: brancas movem de baixo para cima (linha 7 → linha 0).
    Pretas movem de cima para baixo (linha 0 → linha 7).
    """
    white_men: int
    black_men: int
    white_kings: int
    black_kings: int
    turn_white: bool  # True = vez das brancas

    # Cache do hash; calculado sob demanda (mas frozen então ok)
    _hash: int = field(default=0, compare=False, repr=False)

    def __post_init__(self) -> None:
        # Calcula o hash Zobrist e armazena via object.__setattr__ (frozen)
        h = compute_hash(
            self.white_men, self.black_men,
            self.white_kings, self.black_kings,
            self.turn_white,
        )
        object.__setattr__(self, "_hash", h)

    def __hash__(self) -> int:
        return self._hash

    # ------------------------------------------------------------------
    # Propriedades derivadas
    # ------------------------------------------------------------------

    @property
    def white_pieces(self) -> int:
        return self.white_men | self.white_kings

    @property
    def black_pieces(self) -> int:
        return self.black_men | self.black_kings

    @property
    def occupied(self) -> int:
        return self.white_pieces | self.black_pieces

    @property
    def empty(self) -> int:
        return FULL_BOARD & ~self.occupied

    # ------------------------------------------------------------------
    # Aplicar jogada
    # ------------------------------------------------------------------

    def apply_move(self, move: "Move") -> "Position":
        wm = self.white_men
        bm = self.black_men
        wk = self.white_kings
        bk = self.black_kings

        from_bit = 1 << move.from_sq
        to_bit = 1 << move.to_sq

        if self.turn_white:
            if from_bit & wm:
                wm = (wm ^ from_bit) | to_bit
                if move.promotes:
                    wm ^= to_bit
                    wk |= to_bit
            else:  # era dama branca
                wk = (wk ^ from_bit) | to_bit
            # Remove capturas
            bm &= ~move.captures
            bk &= ~move.captures
        else:
            if from_bit & bm:
                bm = (bm ^ from_bit) | to_bit
                if move.promotes:
                    bm ^= to_bit
                    bk |= to_bit
            else:  # era dama preta
                bk = (bk ^ from_bit) | to_bit
            wm &= ~move.captures
            wk &= ~move.captures

        return Position(wm, bm, wk, bk, not self.turn_white)

    # ------------------------------------------------------------------
    # Estado terminal
    # ------------------------------------------------------------------

    def is_terminal(self) -> bool:
        """Posição terminal quando um lado não tem peças ou não tem movimentos."""
        from .movegen import generate_moves
        return (
            not self.white_pieces
            or not self.black_pieces
            or not generate_moves(self)
        )

    # ------------------------------------------------------------------
    # Posição inicial padrão
    # ------------------------------------------------------------------

    @classmethod
    def initial(cls) -> "Position":
        """Posição inicial do jogo. Brancas nas linhas 5-7, pretas nas 0-2."""
        # casas 21-32 (índices 20-31) = brancas
        white_men = 0b_1111_1111_1111 << 20
        # casas 1-12 (índices 0-11) = pretas
        black_men = 0b_1111_1111_1111
        return cls(
            white_men=white_men,
            black_men=black_men,
            white_kings=0,
            black_kings=0,
            turn_white=True,
        )
