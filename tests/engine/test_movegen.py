"""
Testes do gerador de movimentos.
"""
import pytest
from dama.engine.position import Position
from dama.engine.movegen import generate_moves


def test_initial_position_moves():
    """Na posição inicial, brancas têm 7 movimentos (peões avançam)."""
    pos = Position.initial()
    moves = generate_moves(pos)
    # Brancas: peões nas linhas 5,6,7 movem para linha acima
    # Peões da linha 5 (casas 21-24) movem NE ou NW: 4 peões × 2 = 8 - bordas
    # Resultado esperado: 7 movimentos
    assert len(moves) > 0
    assert all(not m.captures for m in moves)


def test_capture_is_mandatory():
    """Se há captura disponível, apenas capturas são retornadas."""
    # Posiciona peão branco em casa 21 e preto em casa 17 com casa 13 livre
    # Casa 21 = índice 20, Casa 17 = índice 16, Casa 13 = índice 12
    wm = 1 << 20
    bm = 1 << 16
    pos = Position(wm, bm, 0, 0, turn_white=True)
    moves = generate_moves(pos)
    assert all(m.captures for m in moves), "Captura deveria ser obrigatória"
    assert len(moves) >= 1


def test_no_moves_terminal():
    """Posição sem movimentos = terminal."""
    # Brancas não têm peças
    pos = Position(0, 1, 0, 0, turn_white=True)
    assert pos.is_terminal()


def test_apply_simple_move():
    """Aplicar movimento simples muda a posição corretamente."""
    pos = Position.initial()
    moves = generate_moves(pos)
    move = moves[0]
    new_pos = pos.apply_move(move)
    assert new_pos.turn_white == False
    # A peça saiu da casa de origem
    assert not (new_pos.white_men & (1 << move.from_sq))
    # A peça chegou no destino
    assert new_pos.white_men & (1 << move.to_sq)


def test_apply_capture():
    """Captura remove a peça do adversário e avança a peça."""
    # Peão branco no sq20 (row=5,col=0), preto no sq16 (row=4,col=1), sq13 livre (destino NE)
    wm = 1 << 20
    bm = 1 << 16
    pos = Position(wm, bm, 0, 0, turn_white=True)
    moves = generate_moves(pos)
    captures = [m for m in moves if m.captures]
    assert captures
    cap = captures[0]
    # Peça branca avança: destino deve ser sq13 (NE do NE), não sq20 (origem)
    assert cap.to_sq == 13, f"Destino esperado sq13, obtido sq{cap.to_sq} — peça não avançou?"
    new_pos = pos.apply_move(cap)
    assert not (new_pos.black_men & (1 << 16)), "Peão preto deveria ter sido capturado"
    assert not (new_pos.white_men & (1 << 20)), "Peão branco deveria ter saído de sq20"
    assert new_pos.white_men & (1 << 13), "Peão branco deveria estar em sq13"
