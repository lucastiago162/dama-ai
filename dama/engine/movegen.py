"""
Gerador de jogadas para damas brasileiras.

Regras críticas:
  1. Capturas são obrigatórias.
  2. Deve-se capturar o MÁXIMO de peças possível.
  3. A mesma peça não pode ser capturada duas vezes no mesmo lance.
  4. Damas movem qualquer número de casas na diagonal.
  5. Promoção a dama ocorre ao final do lance (na casa de destino final).
"""
from __future__ import annotations

from .bitboard import (
    NEIGHBORS, RAY_NE, RAY_NW, RAY_SE, RAY_SW,
    iter_bits, lsb,
    WHITE_PROMOTION_MASK, BLACK_PROMOTION_MASK,
)
from .position import Move, Position


def generate_moves(pos: Position) -> list[Move]:
    """Retorna todas as jogadas legais. Capturas têm prioridade e devem ser máximas."""
    captures = _generate_captures(pos)
    if captures:
        max_len = max(m.captures.bit_count() for m in captures)
        return [m for m in captures if m.captures.bit_count() == max_len]
    return _generate_simple(pos)


# ---------------------------------------------------------------------------
# Capturas de peão
# ---------------------------------------------------------------------------

def _generate_captures(pos: Position) -> list[Move]:
    moves: list[Move] = []
    if pos.turn_white:
        my_men   = pos.white_men
        my_kings = pos.white_kings
        enemies  = pos.black_pieces
        promo    = WHITE_PROMOTION_MASK
    else:
        my_men   = pos.black_men
        my_kings = pos.black_kings
        enemies  = pos.white_pieces
        promo    = BLACK_PROMOTION_MASK

    occupied = pos.occupied

    for sq in iter_bits(my_men):
        _man_capture_rec(sq, sq, occupied, enemies, promo, [], 0, moves)

    for sq in iter_bits(my_kings):
        _king_capture_rec(sq, sq, occupied, enemies, [], 0, moves)

    return moves


def _man_capture_rec(
    origin: int,       # casa onde a peça estava no início do lance
    sq: int,           # posição atual da peça durante a recursão
    occupied: int,
    enemies: int,
    promo_mask: int,
    path: list[int],   # casas visitadas até agora (destinos intermediários)
    captured: int,     # bitmask das peças já capturadas neste lance
    result: list[Move],
) -> bool:
    """
    Gera recursivamente todas as sequências de captura para um peão.
    Retorna True se encontrou pelo menos uma extensão.
    """
    ne, nw, se, sw = NEIGHBORS[sq]
    # (vizinho inimigo em potencial, casa de aterrissagem correspondente)
    jump_pairs = [
        (ne, NEIGHBORS[lsb(ne)][0] if ne else 0),   # NE → aterissa NE do NE = NE[NE[sq]]
        (nw, NEIGHBORS[lsb(nw)][1] if nw else 0),   # NW → aterissa NW do NW = NW[NW[sq]]
        (se, NEIGHBORS[lsb(se)][2] if se else 0),   # SE → aterissa SE do SE = SE[SE[sq]]
        (sw, NEIGHBORS[lsb(sw)][3] if sw else 0),   # SW → aterissa SW do SW = SW[SW[sq]]
    ]

    extended = False
    for enemy_mask, land_mask in jump_pairs:
        if not enemy_mask or not land_mask:
            continue
        enemy_bit = enemy_mask   # já é bitmask de 1 vizinho
        land_bit  = land_mask

        if not (enemy_bit & enemies):
            continue        # sem inimigo nessa direção
        if enemy_bit & captured:
            continue        # peça já capturada neste lance
        # Casa de aterrissagem deve estar vazia ou ser a casa de origem
        origin_bit = 1 << origin
        if land_bit & occupied and land_bit != origin_bit:
            continue

        # Avança a recursão
        new_captured = captured | enemy_bit
        land_sq = lsb(land_bit)
        new_path = path + [land_sq]
        # "Move" a peça virtualmente: remove da posição atual, coloca no destino;
        # remove a peça capturada da ocupação para permitir saltos posteriores.
        new_occupied = (occupied & ~(1 << sq) & ~enemy_bit) | land_bit

        # Promoção: peão deve parar imediatamente ao atingir a fileira de coroação.
        # Não pode continuar capturando a partir dela (regra das damas brasileiras).
        if land_bit & promo_mask:
            result.append(Move(
                from_sq=origin,
                path=tuple(new_path),
                captures=new_captured,
                promotes=True,
            ))
            extended = True
            continue

        deeper = _man_capture_rec(
            origin, land_sq, new_occupied, enemies, promo_mask,
            new_path, new_captured, result,
        )
        if not deeper:
            # Fim da cadeia — registra este lance
            result.append(Move(
                from_sq=origin,
                path=tuple(new_path),
                captures=new_captured,
                promotes=False,
            ))
        extended = True

    return extended


# ---------------------------------------------------------------------------
# Capturas de dama
# ---------------------------------------------------------------------------

def _king_capture_rec(
    origin: int,
    sq: int,
    occupied: int,
    enemies: int,
    path: list[int],
    captured: int,
    result: list[Move],
) -> bool:
    rays = [RAY_NE, RAY_NW, RAY_SE, RAY_SW]
    extended = False

    for ray in rays:
        r = ray[sq]
        enemy_found: int | None = None
        # Percorre o raio até encontrar a primeira peça
        rem = r
        while rem:
            b = rem & -rem
            rem ^= b
            if b & occupied:
                enemy_sq = b.bit_length() - 1
                if b & enemies and not (b & captured):
                    enemy_found = enemy_sq
                break   # bloqueado (aliado ou inimigo)

        if enemy_found is None:
            continue

        enemy_bit = 1 << enemy_found
        # Determina raio oposto para aterrissagem: qual raio levaria de volta
        # Detecta a direção examinando qual ray[sq] contém o enemy
        # e usa o raio oposto a partir do inimigo
        opp_ray = _opposite_ray(sq, enemy_found)
        if opp_ray is None:
            continue

        land_ray = opp_ray[enemy_found]
        origin_bit = 1 << origin
        # Casas acessíveis: vazias ou a origem (para completar multi-salto)
        accessible_rem = land_ray
        while accessible_rem:
            lb = accessible_rem & -accessible_rem
            accessible_rem ^= lb
            # Verificar bloqueio: a casa deve estar vazia ou ser a origem
            if lb & occupied:
                if lb != origin_bit:
                    break   # bloqueado por outra peça
                # É a origem — pode aterrissar aqui mas não continuar além
            land_sq = lb.bit_length() - 1
            new_captured = captured | enemy_bit
            new_path = path + [land_sq]
            new_occupied = (occupied & ~(1 << sq) & ~enemy_bit) | lb

            deeper = _king_capture_rec(
                origin, land_sq, new_occupied, enemies,
                new_path, new_captured, result,
            )
            if not deeper and land_sq != origin:
                result.append(Move(
                    from_sq=origin,
                    path=tuple(new_path),
                    captures=new_captured,
                    promotes=False,
                ))
            extended = True

            if lb == origin_bit:
                break

    return extended


def _opposite_ray(from_sq: int, to_sq: int):
    """Retorna a tabela de raio oposto à direção de from_sq → to_sq."""
    for ray, opp in [
        (RAY_NE, RAY_SW),
        (RAY_NW, RAY_SE),
        (RAY_SE, RAY_NW),
        (RAY_SW, RAY_NE),
    ]:
        if (1 << to_sq) & ray[from_sq]:
            return opp
    return None


# ---------------------------------------------------------------------------
# Movimentos simples
# ---------------------------------------------------------------------------

def _generate_simple(pos: Position) -> list[Move]:
    moves: list[Move] = []
    empty = pos.empty

    if pos.turn_white:
        for sq in iter_bits(pos.white_men):
            ne, nw, _, _ = NEIGHBORS[sq]
            for dest_mask in (ne, nw):
                if dest_mask and dest_mask & empty:
                    dest_sq = lsb(dest_mask)
                    promotes = bool((1 << dest_sq) & WHITE_PROMOTION_MASK)
                    moves.append(Move(sq, (dest_sq,), 0, promotes))
        for sq in iter_bits(pos.white_kings):
            moves.extend(_king_slides(sq, empty))
    else:
        for sq in iter_bits(pos.black_men):
            _, _, se, sw = NEIGHBORS[sq]
            for dest_mask in (se, sw):
                if dest_mask and dest_mask & empty:
                    dest_sq = lsb(dest_mask)
                    promotes = bool((1 << dest_sq) & BLACK_PROMOTION_MASK)
                    moves.append(Move(sq, (dest_sq,), 0, promotes))
        for sq in iter_bits(pos.black_kings):
            moves.extend(_king_slides(sq, empty))

    return moves


def _king_slides(sq: int, empty: int) -> list[Move]:
    moves = []
    for ray in (RAY_NE, RAY_NW, RAY_SE, RAY_SW):
        rem = ray[sq]
        while rem:
            b = rem & -rem
            rem ^= b
            if b & empty:
                dest_sq = b.bit_length() - 1
                moves.append(Move(sq, (dest_sq,), 0, False))
            else:
                break
    return moves
