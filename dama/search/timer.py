"""
Gerenciamento de tempo para busca com iterative deepening.
"""
from __future__ import annotations

import time


class Timer:
    def __init__(self, time_limit_ms: int) -> None:
        self._start = time.perf_counter()
        self._hard = time_limit_ms / 1000.0
        self._soft = self._hard * 0.7  # 70% do tempo = tentar nova iteração
        self._nodes = 0
        self._check_interval = 2048

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000.0

    def is_expired(self) -> bool:
        """Verifica expiração a cada N nós para evitar overhead."""
        self._nodes += 1
        if self._nodes & (self._check_interval - 1):
            return False
        return (time.perf_counter() - self._start) >= self._hard

    def can_start_next_depth(self) -> bool:
        """Deve iniciar próxima iteração de ID?"""
        return (time.perf_counter() - self._start) < self._soft

    def reset_nodes(self) -> None:
        self._nodes = 0
