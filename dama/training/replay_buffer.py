"""
Replay Buffer — armazena exemplos de treinamento gerados pelo self-play.

Cada exemplo é uma tupla (encoded, value):
  encoded : np.ndarray shape (161,) — posição codificada
  value   : float em [-1, +1]       — resultado do ponto de vista das BRANCAS

O buffer tem tamanho máximo fixo (circular). Quando cheio, os exemplos
mais antigos são descartados. A amostragem é uniforme aleatória.

Uso:
    buf = ReplayBuffer(max_size=500_000)
    buf.add_game(examples)           # adiciona exemplos de uma partida
    encoded, values = buf.sample(256) # mini-batch para treino
"""
from __future__ import annotations

import logging
import pickle
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TrainingExample:
    """Um exemplo de treinamento gerado pelo self-play.

    encoded    : posição codificada como vetor float32 (161,)
    value      : resultado em [-1,+1] do ponto de vista das BRANCAS
    turn_white : True se eram as brancas a jogar nessa posição
    """
    encoded: np.ndarray   # shape (161,)
    value: float
    turn_white: bool


class ReplayBuffer:
    """Buffer circular de exemplos de treinamento.

    Args:
        max_size: número máximo de exemplos armazenados
    """

    def __init__(self, max_size: int = 500_000) -> None:
        self._max_size = max_size
        self._buffer: deque[TrainingExample] = deque(maxlen=max_size)

    # ------------------------------------------------------------------
    # Inserção
    # ------------------------------------------------------------------

    def add(self, example: TrainingExample) -> None:
        """Adiciona um único exemplo."""
        self._buffer.append(example)

    def add_game(self, examples: list[TrainingExample]) -> None:
        """Adiciona todos os exemplos de uma partida."""
        self._buffer.extend(examples)

    # ------------------------------------------------------------------
    # Amostragem
    # ------------------------------------------------------------------

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        """Retorna um mini-batch aleatório.

        Returns:
            encoded : np.ndarray shape (batch_size, 161) float32
            values  : np.ndarray shape (batch_size,)     float32
        """
        if len(self._buffer) < batch_size:
            raise ValueError(
                f"Buffer tem apenas {len(self._buffer)} exemplos, "
                f"pediu {batch_size}"
            )
        indices = np.random.choice(len(self._buffer), size=batch_size, replace=False)
        examples = [self._buffer[i] for i in indices]
        encoded = np.stack([e.encoded for e in examples])
        values  = np.array([e.value for e in examples], dtype=np.float32)
        return encoded, values

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Salva o buffer em disco."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(list(self._buffer), f)
        logger.info("ReplayBuffer salvo: %d exemplos → %s", len(self._buffer), path)

    @classmethod
    def load(cls, path: str | Path, max_size: int = 500_000) -> "ReplayBuffer":
        """Carrega um buffer salvo do disco."""
        path = Path(path)
        with open(path, "rb") as f:
            examples: list[TrainingExample] = pickle.load(f)
        buf = cls(max_size=max_size)
        buf._buffer.extend(examples[-max_size:])   # respeita o limite
        logger.info("ReplayBuffer carregado: %d exemplos ← %s", len(buf), path)
        return buf

    # ------------------------------------------------------------------
    # Utilitários
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._buffer)

    def __repr__(self) -> str:
        return f"ReplayBuffer(size={len(self._buffer)}/{self._max_size})"
