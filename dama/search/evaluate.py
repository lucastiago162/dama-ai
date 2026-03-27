"""
Função de avaliação estática do tabuleiro.

Retorna score do ponto de vista das BRANCAS.
Positivo = vantagem das brancas, negativo = vantagem das pretas.
"""
from __future__ import annotations

from ..engine.bitboard import (
    popcount, ROW_MASK, NEIGHBORS,
    RAY_NE, RAY_NW, RAY_SE, RAY_SW,
    iter_bits,
)
from ..engine.position import Position

# ---------------------------------------------------------------------------
# Valores de peças
# ---------------------------------------------------------------------------
MAN_VALUE   = 100
KING_VALUE  = 425

# ---------------------------------------------------------------------------
# Fases do jogo
# ---------------------------------------------------------------------------
_OPENING_THRESHOLD  = 20   # > 20 peças = abertura
_ENDGAME_THRESHOLD  = 12   # ≤ 12 peças = final
_DEEP_END_THRESHOLD = 6    # ≤ 6 peças  = final profundo

# ---------------------------------------------------------------------------
# PST 2D para peões: bônus de avanço (linha) + bônus de coluna (centro)
#
# Colunas centrais (2-5) valem mais que bordas (0, 7).
# Isso guia as aberturas para o centro e penaliza lances de borda.
# ---------------------------------------------------------------------------
_W_ADV_ROW = [0, 30, 25, 20, 15, 10, 5, 0]   # branca avança linha 7→0
_B_ADV_ROW = [0, 5, 10, 15, 20, 25, 30, 0]   # preta avança linha 0→7

_COL_BONUS = {0: -5, 1: 0, 2: 6, 3: 6, 4: 6, 5: 6, 6: 0, 7: -5}

def _sq_col(sq: int) -> int:
    row = sq // 4
    return sq % 4 * 2 + (1 if row % 2 == 0 else 0)

_WHITE_PST = [_W_ADV_ROW[sq // 4] + _COL_BONUS[_sq_col(sq)] for sq in range(32)]
_BLACK_PST = [_B_ADV_ROW[sq // 4] + _COL_BONUS[_sq_col(sq)] for sq in range(32)]

# ---------------------------------------------------------------------------
# Súper-centro: os 4 quadrados mais internos do tabuleiro (linhas 3-4)
#   PDN 14, 15 (idx 13, 14) e PDN 18, 19 (idx 17, 18)
#   Controlar esses quadrados domina as diagonais principais
# ---------------------------------------------------------------------------
SUPER_CENTER_MASK  = (1 << 13) | (1 << 14) | (1 << 17) | (1 << 18)
SUPER_CENTER_BONUS = 12

# Centro amplo (linhas 2-5)
CENTER_MASK  = ROW_MASK[2] | ROW_MASK[3] | ROW_MASK[4] | ROW_MASK[5]
CENTER_BONUS = 8   # reduzido pq o PST 2D já cobre bastante

# Retaguarda
BACK_RANK_BONUS = 15

# ---------------------------------------------------------------------------
# Canto duplo (double corner): par estratégico de cantos em damas brasileiras
#   Brancas: PDN 28,32 = sq 27 (lin6,col7) e sq 31 (lin7,col6)
#   Pretas:  PDN 1, 5  = sq 0  (lin0,col1) e sq 4  (lin1,col0)
# ---------------------------------------------------------------------------
WHITE_DOUBLE_CORNER = (1 << 27) | (1 << 31)
BLACK_DOUBLE_CORNER = (1 << 0)  | (1 << 4)
DOUBLE_CORNER_BONUS = 12

# ---------------------------------------------------------------------------
# Zona de largada (peças que NÃO saíram ainda = atraso de desenvolvimento)
# ---------------------------------------------------------------------------
WHITE_START_ZONE = ROW_MASK[6] | ROW_MASK[7]   # linhas 6-7 = início das brancas
BLACK_START_ZONE = ROW_MASK[0] | ROW_MASK[1]   # linhas 0-1 = início das pretas
DEVELOPMENT_PENALTY = 4   # por peão ainda na zona de largada (fase de abertura)

# ---------------------------------------------------------------------------
# Máscaras de asa esquerda / direita
# ---------------------------------------------------------------------------
_LEFT_MASK  = 0
_RIGHT_MASK = 0
for _sq in range(32):
    if _sq % 4 < 2:
        _LEFT_MASK  |= 1 << _sq
    else:
        _RIGHT_MASK |= 1 << _sq

# ---------------------------------------------------------------------------
# PST para damas (mobilidade máxima + centralização - borda)
# ---------------------------------------------------------------------------
def _build_king_pst() -> list[int]:
    _DEEP_CENTER = ROW_MASK[3] | ROW_MASK[4]
    _EDGE        = ROW_MASK[0] | ROW_MASK[7]
    pst = []
    for sq in range(32):
        mob = popcount(RAY_NE[sq] | RAY_NW[sq] | RAY_SE[sq] | RAY_SW[sq])
        bit = 1 << sq
        cb = 18 if (bit & _DEEP_CENTER) else 0
        ep = 20 if (bit & _EDGE) else 0
        pst.append(mob * 3 + cb - ep)
    return pst

_KING_PST: list[int] = _build_king_pst()

# ---------------------------------------------------------------------------
# Urgência de promoção (endgame)
# ---------------------------------------------------------------------------
_W_PROMO_URGENCY = [0] * 32
_B_PROMO_URGENCY = [0] * 32
for _sq in range(32):
    _row = _sq // 4
    if _row == 1:   _W_PROMO_URGENCY[_sq] = 60
    elif _row == 2: _W_PROMO_URGENCY[_sq] = 35
    elif _row == 3: _W_PROMO_URGENCY[_sq] = 15
    if _row == 6:   _B_PROMO_URGENCY[_sq] = 60
    elif _row == 5: _B_PROMO_URGENCY[_sq] = 35
    elif _row == 4: _B_PROMO_URGENCY[_sq] = 15

# ---------------------------------------------------------------------------
# Distância ao canto mais próximo
# ---------------------------------------------------------------------------
def _build_corner_dist() -> list[int]:
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    dist = []
    for sq in range(32):
        row = sq // 4
        col = sq % 4 * 2 + (1 if row % 2 == 0 else 0)
        d = min(abs(row - cr) + abs(col - cc) for cr, cc in corners)
        dist.append(d)
    return dist

_CORNER_DIST: list[int] = _build_corner_dist()


# ===========================================================================
# Avaliação principal
# ===========================================================================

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
    total  = wm_cnt + bm_cnt + wk_cnt + bk_cnt

    # ---- Material ----
    score = (wm_cnt - bm_cnt) * MAN_VALUE + (wk_cnt - bk_cnt) * KING_VALUE

    # ---- PST 2D (avanço + coluna) ----
    for sq in iter_bits(pos.white_men):
        score += _WHITE_PST[sq]
    for sq in iter_bits(pos.black_men):
        score -= _BLACK_PST[sq]

    # ---- Súper-centro ----
    score += popcount(pos.white_men & SUPER_CENTER_MASK) * SUPER_CENTER_BONUS
    score -= popcount(pos.black_men & SUPER_CENTER_MASK) * SUPER_CENTER_BONUS

    # ---- Centro amplo ----
    score += popcount(pos.white_men & CENTER_MASK) * CENTER_BONUS
    score -= popcount(pos.black_men & CENTER_MASK) * CENTER_BONUS

    # ---- Retaguarda ----
    score += popcount(pos.white_men & ROW_MASK[7]) * BACK_RANK_BONUS
    score -= popcount(pos.black_men & ROW_MASK[0]) * BACK_RANK_BONUS

    # ---- Canto duplo (estratégico em todas as fases) ----
    score += popcount(pos.white_men & WHITE_DOUBLE_CORNER) * DOUBLE_CORNER_BONUS
    score -= popcount(pos.black_men & BLACK_DOUBLE_CORNER) * DOUBLE_CORNER_BONUS

    # ---- PST de damas ----
    for sq in iter_bits(pos.white_kings):
        score += _KING_PST[sq]
    for sq in iter_bits(pos.black_kings):
        score -= _KING_PST[sq]

    # ---- Conectividade (todas as fases) ----
    score += _connectivity_bonus(pos.white_pieces, pos.black_pieces)

    # ---- Mobilidade de peões rápida (todas as fases) ----
    score += _man_mobility_diff(pos)

    # ---- Mobilidade de damas ----
    if wk_cnt or bk_cnt:
        score += _king_mobility_diff(pos) * 3

    # ---- Avanço protegido (peão com apoio atrás) ----
    score += _guarded_advance(pos.white_men, pos.black_men)

    # ---- Abertura: desenvolvimento e equilíbrio de asas ----
    if total > _ENDGAME_THRESHOLD:
        score += _opening_midgame_eval(pos, total)

    # ---- Final ----
    if total <= _ENDGAME_THRESHOLD:
        score += _endgame_eval(pos, wm_cnt, bm_cnt, wk_cnt, bk_cnt, total)

    return score


# ===========================================================================
# Abertura e meio-jogo
# ===========================================================================

def _opening_midgame_eval(pos: Position, total: int) -> int:
    score = 0

    # Distribuição de asas (evita concentração em uma ala)
    score += _wing_balance(pos.white_pieces, pos.black_pieces)

    # Tempo de desenvolvimento: peças ainda na zona de largada = atraso
    if total > _OPENING_THRESHOLD:
        # Fase de abertura (>20 peças): penaliza fortemente peças não desenvolvidas
        w_undeveloped = popcount(pos.white_men & WHITE_START_ZONE)
        b_undeveloped = popcount(pos.black_men & BLACK_START_ZONE)
        score -= w_undeveloped * DEVELOPMENT_PENALTY
        score += b_undeveloped * DEVELOPMENT_PENALTY
    else:
        # Meio-jogo (13-20 peças): penaliza com metade do peso
        w_undeveloped = popcount(pos.white_men & WHITE_START_ZONE)
        b_undeveloped = popcount(pos.black_men & BLACK_START_ZONE)
        score -= w_undeveloped * (DEVELOPMENT_PENALTY // 2)
        score += b_undeveloped * (DEVELOPMENT_PENALTY // 2)

    return score


def _connectivity_bonus(white_pieces: int, black_pieces: int) -> int:
    """Peças com amigos adjacentes valem +6 cada (difíceis de isolar/capturar)."""
    w = 0
    for sq in iter_bits(white_pieces):
        ne, nw, se, sw = NEIGHBORS[sq]
        if (ne | nw | se | sw) & white_pieces:
            w += 1
    b = 0
    for sq in iter_bits(black_pieces):
        ne, nw, se, sw = NEIGHBORS[sq]
        if (ne | nw | se | sw) & black_pieces:
            b += 1
    return (w - b) * 6


def _man_mobility_diff(pos: Position) -> int:
    """Mobilidade dos peões (O(n), sem generate_moves): +4 por peão com casa livre."""
    empty = pos.empty
    w = 0
    for sq in iter_bits(pos.white_men):
        ne, nw, _, _ = NEIGHBORS[sq]
        if (ne & empty) or (nw & empty):
            w += 1
    b = 0
    for sq in iter_bits(pos.black_men):
        _, _, se, sw = NEIGHBORS[sq]
        if (se & empty) or (sw & empty):
            b += 1
    return (w - b) * 4


def _guarded_advance(white_men: int, black_men: int) -> int:
    """Peão avançado com apoio atrás (cadeia de ataque sólida)."""
    score = 0
    for sq in iter_bits(white_men):
        row = sq // 4
        if 1 <= row <= 4:
            _, _, se, sw = NEIGHBORS[sq]
            if (se | sw) & white_men:
                score += 18 if row <= 2 else 12
    for sq in iter_bits(black_men):
        row = sq // 4
        if 3 <= row <= 6:
            ne, nw, _, _ = NEIGHBORS[sq]
            if (ne | nw) & black_men:
                score -= 18 if row >= 5 else 12
    return score


def _wing_balance(white_pieces: int, black_pieces: int) -> int:
    """Penaliza concentração excessiva em uma asa (>75% das peças)."""
    score = 0
    for pieces, sign in ((white_pieces, 1), (black_pieces, -1)):
        total = popcount(pieces)
        if total < 4:
            continue
        left  = popcount(pieces & _LEFT_MASK)
        right = total - left
        if abs(left - right) >= total * 3 // 4:
            score -= sign * 12
    return score


# ===========================================================================
# Final
# ===========================================================================

def _endgame_eval(
    pos: Position,
    wm_cnt: int, bm_cnt: int,
    wk_cnt: int, bk_cnt: int,
    total: int,
) -> int:
    score = 0

    for sq in iter_bits(pos.white_men):
        score += _W_PROMO_URGENCY[sq]
    for sq in iter_bits(pos.black_men):
        score -= _B_PROMO_URGENCY[sq]

    score += _mobility_bonus(pos)

    if wm_cnt == 0 and bm_cnt == 0 and (wk_cnt or bk_cnt):
        score += _kings_only_eval(pos, wk_cnt, bk_cnt)

    if wk_cnt and wm_cnt:
        score += _king_escort(pos, side_white=True)
    if bk_cnt and bm_cnt:
        score -= _king_escort(pos, side_white=False)

    tempo = 8 if total <= _DEEP_END_THRESHOLD else 4
    score += tempo if pos.turn_white else -tempo

    return score


def _king_mobility_diff(pos: Position) -> int:
    """Casas acessíveis por ray traversal para cada dama."""
    def _reach(kings: int, occupied: int) -> int:
        total = 0
        for sq in iter_bits(kings):
            for ray in (RAY_NE, RAY_NW, RAY_SE, RAY_SW):
                rem = ray[sq]
                while rem:
                    b = rem & -rem
                    rem ^= b
                    if b & occupied:
                        break
                    total += 1
        return total

    occ = pos.occupied
    w = _reach(pos.white_kings, occ) if pos.white_kings else 0
    b = _reach(pos.black_kings, occ) if pos.black_kings else 0
    return w - b


def _kings_only_eval(pos: Position, wk_cnt: int, bk_cnt: int) -> int:
    """Damas vs damas: encurrala adversário para os cantos."""
    score = 0
    if wk_cnt > bk_cnt:
        for sq in iter_bits(pos.black_kings):
            score += (7 - _CORNER_DIST[sq]) * 20
        if pos.black_kings and pos.white_kings:
            b_sq = (pos.black_kings & -pos.black_kings).bit_length() - 1
            b_row = b_sq // 4
            b_col = b_sq % 4 * 2 + (1 if (b_sq // 4) % 2 == 0 else 0)
            for sq in iter_bits(pos.white_kings):
                w_row = sq // 4
                w_col = sq % 4 * 2 + (1 if (sq // 4) % 2 == 0 else 0)
                score += max(0, 14 - abs(w_row - b_row) - abs(w_col - b_col)) * 5
    elif bk_cnt > wk_cnt:
        for sq in iter_bits(pos.white_kings):
            score -= (7 - _CORNER_DIST[sq]) * 20
        if pos.white_kings and pos.black_kings:
            w_sq = (pos.white_kings & -pos.white_kings).bit_length() - 1
            w_row = w_sq // 4
            w_col = w_sq % 4 * 2 + (1 if (w_sq // 4) % 2 == 0 else 0)
            for sq in iter_bits(pos.black_kings):
                b_row = sq // 4
                b_col = sq % 4 * 2 + (1 if (sq // 4) % 2 == 0 else 0)
                score -= max(0, 14 - abs(b_row - w_row) - abs(b_col - w_col)) * 5
    return score


def _king_escort(pos: Position, side_white: bool) -> int:
    """Dama próxima aos próprios peões mais avançados."""
    if side_white:
        kings   = pos.white_kings
        men     = pos.white_men
        best_row = min(sq // 4 for sq in iter_bits(men)) if men else 7
    else:
        kings   = pos.black_kings
        men     = pos.black_men
        best_row = max(sq // 4 for sq in iter_bits(men)) if men else 0
    bonus = 0
    for sq in iter_bits(kings):
        dist = abs(sq // 4 - best_row)
        if dist <= 2:   bonus += 20
        elif dist <= 4: bonus += 8
    return bonus


def _mobility_bonus(pos: Position) -> int:
    """Mobilidade total via generate_moves (apenas no endgame)."""
    from ..engine.movegen import generate_moves
    if pos.turn_white:
        w_mob = len(generate_moves(pos))
        b_pos = Position(pos.white_men, pos.black_men, pos.white_kings, pos.black_kings, False)
        b_mob = len(generate_moves(b_pos))
    else:
        b_mob = len(generate_moves(pos))
        w_pos = Position(pos.white_men, pos.black_men, pos.white_kings, pos.black_kings, True)
        w_mob = len(generate_moves(w_pos))
    return (w_mob - b_mob) * 5
