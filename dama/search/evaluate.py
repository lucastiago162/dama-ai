"""
Função de avaliação estática do tabuleiro.

Retorna score do ponto de vista das BRANCAS.
Positivo = vantagem das brancas, negativo = vantagem das pretas.
"""
from __future__ import annotations

from ..engine.bitboard import popcount, ROW_MASK, RAY_NE, RAY_NW, RAY_SE, RAY_SW, iter_bits
from ..engine.position import Position

# ---------------------------------------------------------------------------
# Valores de peças
# ---------------------------------------------------------------------------
MAN_VALUE   = 100
KING_VALUE  = 425   # Dama vale muito mais que 3 peões — penaliza sacrifício fácil

# ---------------------------------------------------------------------------
# Bônus posicionais para peões
# ---------------------------------------------------------------------------
# Brancas avançam de linha 7 → linha 0 (promoção na linha 0)
_WHITE_ADV  = [0, 30, 25, 20, 15, 10, 5, 0]
# Pretas avançam de linha 0 → linha 7 (promoção na linha 7)
_BLACK_ADV  = [0, 5, 10, 15, 20, 25, 30, 0]

# Centro 4x4 (casas nas linhas 2-5)
CENTER_MASK = ROW_MASK[2] | ROW_MASK[3] | ROW_MASK[4] | ROW_MASK[5]
CENTER_BONUS = 12

# Bônus por manter peças na retaguarda (dificulta promoção adversária)
BACK_RANK_BONUS = 15

# ---------------------------------------------------------------------------
# Tabela de valor posicional para damas (pré-computada — lookup O(1) por casa)
#
# Combina três fatores:
#   - Mobilidade máxima da casa (quantas casas a dama alcança sem peças no caminho)
#   - Centralização (linhas 3-4 = coração do tabuleiro)
#   - Penalidade de borda (linhas 0 e 7: menos diagonais, mais fácil de encurralar)
# ---------------------------------------------------------------------------
def _build_king_pst() -> list[int]:
    _DEEP_CENTER = ROW_MASK[3] | ROW_MASK[4]
    _EDGE        = ROW_MASK[0] | ROW_MASK[7]
    pst = []
    for sq in range(32):
        # Mobilidade máxima (sem peças no tabuleiro)
        mob = popcount(RAY_NE[sq] | RAY_NW[sq] | RAY_SE[sq] | RAY_SW[sq])
        bit = 1 << sq
        center_bonus = 18 if (bit & _DEEP_CENTER) else 0
        edge_penalty = 20 if (bit & _EDGE) else 0
        pst.append(mob * 3 + center_bonus - edge_penalty)
    return pst

_KING_PST: list[int] = _build_king_pst()


def evaluate(pos: Position) -> int:
    """Avaliação do ponto de vista das brancas."""
    if not pos.white_pieces:
        return -10_000
    if not pos.black_pieces:
        return +10_000

    wm_cnt = popcount(pos.white_men)
    bm_cnt = popcount(pos.black_men)
    wk_cnt = popcount(pos.white_kings)
    bk_cnt = popcount(pos.black_kings)

    score = (wm_cnt - bm_cnt) * MAN_VALUE + (wk_cnt - bk_cnt) * KING_VALUE

    # Bônus de avanço dos peões
    score += _advancement(pos.white_men, is_white=True)
    score -= _advancement(pos.black_men, is_white=False)

    # Controle do centro (peões)
    score += popcount(pos.white_men & CENTER_MASK) * CENTER_BONUS
    score -= popcount(pos.black_men & CENTER_MASK) * CENTER_BONUS

    # Proteção da retaguarda
    score += popcount(pos.white_men & ROW_MASK[7]) * BACK_RANK_BONUS
    score -= popcount(pos.black_men & ROW_MASK[0]) * BACK_RANK_BONUS

    # Avaliação posicional das damas via tabela pré-computada (rápida)
    if wk_cnt:
        for sq in iter_bits(pos.white_kings):
            score += _KING_PST[sq]
    if bk_cnt:
        for sq in iter_bits(pos.black_kings):
            score -= _KING_PST[sq]

    # Endgame: mobilidade total (peões + damas)
    total = wm_cnt + bm_cnt + wk_cnt + bk_cnt
    if total <= 8:
        score += _mobility_bonus(pos)

    return score


def _advancement(men: int, is_white: bool) -> int:
    adv_table = _WHITE_ADV if is_white else _BLACK_ADV
    bonus = 0
    for r in range(8):
        cnt = popcount(men & ROW_MASK[r])
        bonus += cnt * adv_table[r]
    return bonus



def _mobility_bonus(pos: Position) -> int:
    from ..engine.movegen import generate_moves
    orig_turn = pos.turn_white
    if orig_turn:
        w_mob = len(generate_moves(pos))
        b_pos = Position(pos.white_men, pos.black_men, pos.white_kings, pos.black_kings, False)
        b_mob = len(generate_moves(b_pos))
    else:
        b_mob = len(generate_moves(pos))
        w_pos = Position(pos.white_men, pos.black_men, pos.white_kings, pos.black_kings, True)
        w_mob = len(generate_moves(w_pos))
    return (w_mob - b_mob) * 5
