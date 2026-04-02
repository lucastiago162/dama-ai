"""
Buffer circular para armazenar exemplos de treino.

Mantém os últimos N exemplos e permite amostragem aleatória para mini-batches.
"""
from __future__ import annotations

import random
from collections import deque

import numpy as np

from .self_play import TrainingExample


class ReplayBuffer:
    """Buffer circular de exemplos de treino."""

    def __init__(self, max_size: int = 50_000) -> None:
        self._buffer: deque[TrainingExample] = deque(maxlen=max_size)

    def add(self, examples: list[TrainingExample]) -> None:
        """Adiciona exemplos ao buffer."""
        self._buffer.extend(examples)

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Amostra um mini-batch aleatório.

        Returns:
            positions: (batch, 6, 8, 8)
            policies: (batch, 1024)
            values: (batch, 1)
        """
        batch = random.sample(list(self._buffer), min(batch_size, len(self)))
        positions = np.stack([ex.position_array for ex in batch])
        policies = np.stack([ex.policy_target for ex in batch])
        values = np.array([[ex.value_target] for ex in batch], dtype=np.float32)
        return positions, policies, values

    def __len__(self) -> int:
        return len(self._buffer)

    def clear(self) -> None:
        self._buffer.clear()
