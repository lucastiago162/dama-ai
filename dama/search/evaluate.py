"""
Função de avaliação estática do tabuleiro.

Retorna score do ponto de vista das BRANCAS.
Positivo = vantagem das brancas, negativo = vantagem das pretas.
"""
from __future__ import annotations

from ..engine.bitboard import popcount, ROW_MASK
from ..engine.position import Position

# ---------------------------------------------------------------------------
# Valores de peças
# ---------------------------------------------------------------------------
MAN_VALUE   = 100
KING_VALUE  = 300

# ---------------------------------------------------------------------------
# Bônus posicionais para peões
# Progresso em direção à promoção: linha mais avançada = mais pontos
# ---------------------------------------------------------------------------
# Brancas avançam de linha 7 → linha 0 (promoção na linha 0)
_WHITE_ADV  = [0, 5, 10, 15, 20, 25, 30, 0]   # bônus por linha (0=promoção)
# Pretas avançam de linha 0 → linha 7 (promoção na linha 7)
_BLACK_ADV  = [0, 30, 25, 20, 15, 10, 5, 0]

WHITE_ADV_MASK = [_WHITE_ADV[r] * ROW_MASK[r] for r in range(8)]
BLACK_ADV_MASK = [_BLACK_ADV[r] * ROW_MASK[r] for r in range(8)]

# Centro 4x4 (casas 10-13, 14-19 aproximadas via máscara)
CENTER_MASK = (
    ROW_MASK[2] | ROW_MASK[3] | ROW_MASK[4] | ROW_MASK[5]
)
CENTER_BONUS = 10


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

    # Controle do centro
    score += popcount(pos.white_men & CENTER_MASK) * CENTER_BONUS
    score -= popcount(pos.black_men & CENTER_MASK) * CENTER_BONUS

    # Endgame: mobilidade das damas
    total = wm_cnt + bm_cnt + wk_cnt + bk_cnt
    if total <= 8:
        from ..engine.movegen import generate_moves
        score += _mobility_bonus(pos)

    return score


def _advancement(men: int, is_white: bool) -> int:
    bonus = 0
    adv_masks = WHITE_ADV_MASK if is_white else BLACK_ADV_MASK
    for r in range(8):
        cnt = popcount(men & ROW_MASK[r])
        bonus += cnt * (WHITE_ADV_MASK[r] if is_white else BLACK_ADV_MASK[r])
    return bonus


def _mobility_bonus(pos: Position) -> int:
    from ..engine.movegen import generate_moves
    # Aproximação: conta movimentos possíveis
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
