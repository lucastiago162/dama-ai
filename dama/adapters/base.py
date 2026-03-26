"""
Interface abstrata para adaptadores de sites de damas.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..engine.position import Move, Position


class BoardAdapter(ABC):

    async def setup_context(self, context) -> None:
        """Injeta scripts/interceptors no contexto do navegador (antes das páginas carregarem)."""
        pass

    @property
    @abstractmethod
    def url_pattern(self) -> str:
        """Regex que corresponde à URL do site."""
        ...

    @abstractmethod
    async def get_side(self, page) -> bool:
        """Retorna True se o bot está jogando com as brancas."""
        ...

    @abstractmethod
    async def wait_for_our_turn(self, page) -> None:
        """Aguarda até que seja a vez do bot."""
        ...

    @abstractmethod
    async def read_position(self, page) -> Position:
        """Lê o estado do tabuleiro a partir do DOM."""
        ...

    @abstractmethod
    async def execute_move(self, page, move: Move) -> None:
        """Executa a jogada no navegador (cliques)."""
        ...
