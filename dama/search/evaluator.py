"""
Protocolo para avaliadores de posição.

Qualquer callable que receba Position e retorne int (ponto de vista das brancas)
pode ser usado como avaliador no Searcher.
"""
from __future__ import annotations

from typing import Protocol

from ..engine.position import Position


class Evaluator(Protocol):
    def __call__(self, pos: Position) -> int: ...
