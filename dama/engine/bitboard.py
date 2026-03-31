"""
Representação bitboard para damas brasileiras (8x8, 32 casas escuras).

Layout PDN padrão — casas escuras numeradas 1-32, esquerda para direita,
cima para baixo. Internamente usamos índices 0-31 (bit i = casa i+1).

Esquema visual (colunas 0-7, linhas 0-7):
  linha 0:  _  1  _  2  _  3  _  4     (casas escuras nas cols 1,3,5,7)
  linha 1:  5  _  6  _  7  _  8  _
  linha 2:  _  9  _ 10  _ 11  _ 12
  linha 3: 13  _ 14  _ 15  _ 16  _
  linha 4:  _ 17  _ 18  _ 19  _ 20
  linha 5: 21  _ 22  _ 23  _ 24  _
  linha 6:  _ 25  _ 26  _ 27  _ 28
  linha 7: 29  _ 30  _ 31  _ 32  _

Brancas começam embaixo (casas 21-32), pretas em cima (casas 1-12).
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Constantes de máscara de linha/coluna
# ---------------------------------------------------------------------------

FULL_BOARD: int = 0xFFFF_FFFF  # todos 32 bits


def _sq(row: int, col: int) -> int:
    """Converte (linha, coluna) em índice 0-31. col deve ser ímpar em linhas
    pares e par em linhas ímpares (casas escuras apenas)."""
    return (row * 4) + (col // 2)


def _bit(sq: int) -> int:
    return 1 << sq


# Máscaras de linhas (para detectar promoção)
ROW_MASK: list[int] = [0] * 8
for _r in range(8):
    for _c in range(8):
        # casa escura: par em linha ímpar, ímpar em linha par
        if (_r % 2 == 0 and _c % 2 == 1) or (_r % 2 == 1 and _c % 2 == 0):
            ROW_MASK[_r] |= _bit(_sq(_r, _c))

WHITE_PROMOTION_MASK = ROW_MASK[0]   # linha 0 = promoção das brancas
BLACK_PROMOTION_MASK = ROW_MASK[7]   # linha 7 = promoção das pretas

# ---------------------------------------------------------------------------
# Pré-computação dos vizinhos diagonais e raios
# ---------------------------------------------------------------------------

def _neighbors_and_rays() -> tuple[
    list[tuple[int, int, int, int]],   # NEIGH[sq] = (ne_mask, nw_mask, se_mask, sw_mask)
    list[int], list[int], list[int], list[int],  # RAY_NE, RAY_NW, RAY_SE, RAY_SW
]:
    """Pré-computa vizinhos imediatos e raios completos para cada casa."""

    def sq_to_rc(sq: int) -> tuple[int, int]:
        row = sq // 4
        col_offset = sq % 4
        if row % 2 == 0:  # linha par: casas escuras nas colunas ímpares
            col = col_offset * 2 + 1
        else:              # linha ímpar: casas escuras nas colunas pares
            col = col_offset * 2
        return row, col

    def rc_to_sq(row: int, col: int) -> int | None:
        if row < 0 or row > 7 or col < 0 or col > 7:
            return None
        if row % 2 == 0 and col % 2 == 0:
            return None  # casa branca
        if row % 2 == 1 and col % 2 == 1:
            return None  # casa branca
        return row * 4 + col // 2

    neigh: list[tuple[int, int, int, int]] = []
    ray_ne: list[int] = []
    ray_nw: list[int] = []
    ray_se: list[int] = []
    ray_sw: list[int] = []

    for sq in range(32):
        r, c = sq_to_rc(sq)
        directions = [(-1, +1), (-1, -1), (+1, +1), (+1, -1)]  # NE NW SE SW
        masks = []
        rays_sq = []
        for dr, dc in directions:
            imm = rc_to_sq(r + dr, c + dc)
            masks.append(_bit(imm) if imm is not None else 0)
            # raio completo
            ray = 0
            nr, nc = r + dr, c + dc
            while 0 <= nr <= 7 and 0 <= nc <= 7:
                s = rc_to_sq(nr, nc)
                if s is not None:
                    ray |= _bit(s)
                nr += dr
                nc += dc
            rays_sq.append(ray)
        neigh.append(tuple(masks))  # type: ignore[arg-type]
        ray_ne.append(rays_sq[0])
        ray_nw.append(rays_sq[1])
        ray_se.append(rays_sq[2])
        ray_sw.append(rays_sq[3])

    return neigh, ray_ne, ray_nw, ray_se, ray_sw


NEIGHBORS, RAY_NE, RAY_NW, RAY_SE, RAY_SW = _neighbors_and_rays()

# Agrupa raios por direção para iterar facilmente
RAYS: list[list[int]] = [RAY_NE, RAY_NW, RAY_SE, RAY_SW]

# ---------------------------------------------------------------------------
# Utilitários bit
# ---------------------------------------------------------------------------

def popcount(x: int) -> int:
    return x.bit_count()  # Python 3.10+ — ~10× mais rápido que bin().count()


def lsb(x: int) -> int:
    """Índice do bit menos significativo."""
    return (x & -x).bit_length() - 1


def iter_bits(x: int):
    """Itera sobre os índices dos bits setados."""
    while x:
        b = x & -x
        yield b.bit_length() - 1
        x ^= b


# ---------------------------------------------------------------------------
# Tabela de hash Zobrist
# ---------------------------------------------------------------------------

import random as _random

_rng = _random.Random(0xDA4A_A1)

# zobrist_table[sq][piece_type] onde piece_type: 0=wm, 1=bm, 2=wk, 3=bk
ZOBRIST_TABLE: list[list[int]] = [
    [_rng.getrandbits(64) for _ in range(4)]
    for _ in range(32)
]
ZOBRIST_TURN: int = _rng.getrandbits(64)


def compute_hash(wm: int, bm: int, wk: int, bk: int, turn_white: bool) -> int:
    h = 0
    for sq in iter_bits(wm):
        h ^= ZOBRIST_TABLE[sq][0]
    for sq in iter_bits(bm):
        h ^= ZOBRIST_TABLE[sq][1]
    for sq in iter_bits(wk):
        h ^= ZOBRIST_TABLE[sq][2]
    for sq in iter_bits(bk):
        h ^= ZOBRIST_TABLE[sq][3]
    if not turn_white:
        h ^= ZOBRIST_TURN
    return h
