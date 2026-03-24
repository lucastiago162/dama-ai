"""
Testes da busca alpha-beta.
"""
import pytest
from dama.engine.position import Position
from dama.search.alphabeta import Searcher
from dama.search.tt import TranspositionTable


def make_searcher() -> Searcher:
    return Searcher(TranspositionTable(size_mb=8))


def test_search_returns_move():
    """A busca deve retornar um movimento válido a partir da posição inicial."""
    pos = Position.initial()
    s = make_searcher()
    move = s.search(pos, time_limit_ms=2000)
    assert move is not None


def test_search_captures_forced_win():
    """Em posição com captura óbvia, deve capturar."""
    # Peão branco em sq 20, preto em sq 16, destino sq 12 livre
    wm = 1 << 20
    bm = 1 << 16
    pos = Position(wm, bm, 0, 0, turn_white=True)
    s = make_searcher()
    move = s.search(pos, time_limit_ms=1000)
    assert move.captures, "Deveria capturar a peça preta"


def test_search_does_not_throw():
    """A busca não deve lançar exceção em posição normal."""
    pos = Position.initial()
    s = make_searcher()
    try:
        s.search(pos, time_limit_ms=500)
    except Exception as e:
        pytest.fail(f"Busca lançou exceção: {e}")
