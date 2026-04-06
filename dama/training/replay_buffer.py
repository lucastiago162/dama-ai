"""
Replay Buffer — armazena exemplos de treinamento gerados pelo self-play.

Cada exemplo é uma tupla (encoded, value, policy):
  encoded : np.ndarray shape (161,) — posição codificada
  value   : float em [-1, +1]       — resultado do ponto de vista das BRANCAS
  policy  : np.ndarray shape (1024,) ou None — distribuição de visitas MCTS
            (None para exemplos gerados antes da adição da policy head)

O buffer tem tamanho máximo fixo (circular). Quando cheio, os exemplos
mais antigos são descartados. A amostragem é uniforme aleatória.

Compatibilidade retroativa:
  Exemplos carregados de buffers antigos (sem campo policy) são tratados
  com policy=None e contribuem apenas para o value loss durante treino.
"""
from __future__ import annotations

import logging
import pickle
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TrainingExample:
    """Um exemplo de treinamento gerado pelo self-play.

    encoded    : posição codificada como vetor float32 (161,)
    value      : resultado em [-1,+1] do ponto de vista das BRANCAS
                 (blend de MCTS Q + outcome final — ver config.value_td_lambda)
    turn_white : True se eram as brancas a jogar nessa posição
    policy     : distribuição de visitas MCTS como array (POLICY_SIZE,),
                 ou None para exemplos sem policy (compatibilidade retroativa)
    """
    encoded: np.ndarray        # shape (161,)
    value: float
    turn_white: bool
    policy: Optional[np.ndarray] = field(default=None)  # shape (1024,)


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

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Retorna um mini-batch aleatório.

        Returns:
            encoded  : np.ndarray shape (batch_size, 161) float32
            values   : np.ndarray shape (batch_size,)     float32
            policies : np.ndarray shape (batch_size, 1024) float32,
                       ou None se nenhum exemplo no batch tiver policy
        """
        if len(self._buffer) < batch_size:
            raise ValueError(
                f"Buffer tem apenas {len(self._buffer)} exemplos, "
                f"pediu {batch_size}"
            )
        # replace=True: amostragem com reposição — padrão em replay buffers.
        # Com replace=False e buffer pequeno, os mesmos exemplos sempre aparecem juntos.
        indices = np.random.choice(len(self._buffer), size=batch_size, replace=True)
        examples = [self._buffer[i] for i in indices]

        encoded = np.stack([e.encoded for e in examples])
        values  = np.array([e.value for e in examples], dtype=np.float32)

        # Policy: compatibilidade retroativa com exemplos sem policy
        policies_list = [getattr(e, "policy", None) for e in examples]
        has_any_policy = any(p is not None for p in policies_list)

        if has_any_policy:
            from ..neural.encoding import POLICY_SIZE
            zero = np.zeros(POLICY_SIZE, dtype=np.float32)
            policies = np.stack([p if p is not None else zero for p in policies_list])
        else:
            policies = None

        return encoded, values, policies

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
        buf._buffer.extend(examples[-max_size:])
        logger.info("ReplayBuffer carregado: %d exemplos ← %s", len(buf), path)
        return buf

    # ------------------------------------------------------------------
    # Utilitários
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._buffer)

    def __repr__(self) -> str:
        return f"ReplayBuffer(size={len(self._buffer)}/{self._max_size})"
