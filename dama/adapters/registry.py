"""
Registro de adaptadores de sites.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .base import BoardAdapter

if TYPE_CHECKING:
    pass

_ADAPTERS: list[type[BoardAdapter]] = []


def register(cls: type[BoardAdapter]) -> type[BoardAdapter]:
    """Decorador para registrar um adaptador."""
    _ADAPTERS.append(cls)
    return cls


def get_adapter(url: str) -> BoardAdapter:
    """Retorna uma instância do adaptador que corresponde à URL."""
    for cls in _ADAPTERS:
        if re.search(cls.url_pattern, url):  # type: ignore[arg-type]
            return cls()
    raise ValueError(
        f"Nenhum adaptador registrado para a URL: {url}\n"
        f"Adaptadores disponíveis: {[c.__name__ for c in _ADAPTERS]}"
    )
