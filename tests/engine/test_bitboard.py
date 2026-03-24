"""Testes para utilitários bitboard."""
import pytest
from dama.engine.bitboard import (
    popcount, lsb, iter_bits,
    NEIGHBORS, RAY_NE, RAY_NW, RAY_SE, RAY_SW,
    WHITE_PROMOTION_MASK, BLACK_PROMOTION_MASK,
    ROW_MASK,
)


def test_popcount():
    assert popcount(0) == 0
    assert popcount(0b1111) == 4
    assert popcount(0xFFFF_FFFF) == 32


def test_lsb():
    assert lsb(0b1000) == 3
    assert lsb(0b0001) == 0
    assert lsb(0b1100) == 2


def test_iter_bits():
    result = list(iter_bits(0b10110))
    assert sorted(result) == [1, 2, 4]


def test_row_masks_disjoint():
    combined = 0
    for mask in ROW_MASK:
        assert combined & mask == 0, "Máscaras de linha se sobrepõem"
        combined |= mask
    assert popcount(combined) == 32


def test_promotion_masks():
    assert popcount(WHITE_PROMOTION_MASK) == 4
    assert popcount(BLACK_PROMOTION_MASK) == 4
    assert WHITE_PROMOTION_MASK & BLACK_PROMOTION_MASK == 0


def test_neighbors_symmetry():
    """NE de sq deve ter sq como SW de seu vizinho NE."""
    for sq in range(32):
        ne_mask, nw_mask, se_mask, sw_mask = NEIGHBORS[sq]
        if ne_mask:
            ne_sq = lsb(ne_mask)
            # O vizinho NE de sq deve ter sq como seu vizinho SW
            _, _, _, sw_of_ne = NEIGHBORS[ne_sq]
            assert sw_of_ne == (1 << sq), f"Simetria falhou para sq={sq}"


def test_rays_nonempty():
    """Toda casa deve ter pelo menos um raio não vazio."""
    for sq in range(32):
        total = RAY_NE[sq] | RAY_NW[sq] | RAY_SE[sq] | RAY_SW[sq]
        assert total != 0, f"Casa {sq} sem raios"
