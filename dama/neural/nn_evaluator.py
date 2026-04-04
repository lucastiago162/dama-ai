"""
NNEvaluator — avaliador baseado em rede neural.

Implementa a interface Evaluator (dama/search/evaluator.py) usando DamaNet.
O valor de saída da rede é em [-1, +1]; multiplicamos por VALUE_SCALE para
ficar na mesma grandeza do avaliador heurístico (~centenas/milhares de pontos).

Métodos adicionais para o pipeline AlphaZero:
  policy_priors(pos, moves) → {move: prior}   — priors para o MCTS

Compatibilidade retroativa:
  Checkpoints antigos (sem policy head) são carregados com strict=False;
  a policy head inicializa aleatoriamente e é treinada a partir daí.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from ..engine.position import Position
from ..search.evaluator import Evaluator
from .encoding import position_to_tensor, positions_to_tensor, move_to_idx
from .model import DamaNet

if TYPE_CHECKING:
    from ..engine.position import Move

logger = logging.getLogger(__name__)

# Fator de escala: saída tanh [-1,+1] → escala heurística (~[-1000,+1000])
VALUE_SCALE = 1_000.0

# Tamanho máximo de lote para inferência em CPU
DEFAULT_BATCH_SIZE = 256


class NNEvaluator:
    """Avaliador de posições usando DamaNet.

    Implementa a interface Evaluator sem herança explícita (duck typing).
    """

    def __init__(self, model: DamaNet, batch_size: int = DEFAULT_BATCH_SIZE) -> None:
        self._model = model
        self._model.eval()
        self._batch_size = batch_size
        self._device = next(model.parameters()).device

    # ------------------------------------------------------------------
    # Interface Evaluator
    # ------------------------------------------------------------------

    def evaluate(self, pos: Position) -> float:
        """Avalia uma posição. Retorna float na escala heurística."""
        tensor = position_to_tensor(pos).unsqueeze(0).to(self._device)
        with torch.no_grad():
            value, _ = self._model(tensor)
        return value.item() * VALUE_SCALE

    def evaluate_batch(self, positions: list[Position]) -> list[float]:
        """Avalia em lote — muito mais eficiente que chamar evaluate() N vezes."""
        results: list[float] = []
        for start in range(0, len(positions), self._batch_size):
            batch = positions[start : start + self._batch_size]
            tensor = positions_to_tensor(batch).to(self._device)
            with torch.no_grad():
                values, _ = self._model(tensor)
            results.extend(v * VALUE_SCALE for v in values.squeeze(1).tolist())
        return results

    # ------------------------------------------------------------------
    # Policy (para o MCTS)
    # ------------------------------------------------------------------

    def policy_priors(self, pos: Position, moves: "list[Move]") -> "dict[Move, float]":
        """Retorna prior de política para cada lance legal.

        Roda a policy head sobre `pos` e aplica softmax apenas sobre os
        índices correspondentes aos lances legais. Lances ilegais não
        recebem probabilidade.

        Args:
            pos   : posição atual
            moves : lances legais (lista não vazia)

        Returns:
            {move: prior} com probabilidades somando 1.0
        """
        if not moves:
            return {}

        tensor = position_to_tensor(pos).unsqueeze(0).to(self._device)
        with torch.no_grad():
            _, policy_logits = self._model(tensor)

        logits = policy_logits.squeeze(0)  # (POLICY_SIZE,)

        # Extrai logits apenas dos lances legais e aplica softmax
        indices = [move_to_idx(m) for m in moves]
        legal_logits = logits[indices]
        probs = F.softmax(legal_logits, dim=0).tolist()

        return {m: p for m, p in zip(moves, probs)}

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Salva o modelo em disco."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": self._model.state_dict(),
            "hidden_size": self._model.hidden_size,
            "n_blocks": self._model.n_blocks,
            "has_policy": True,
        }, path)
        logger.info("Modelo salvo em %s (%d parâmetros)", path, self._model.num_parameters)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> "NNEvaluator":
        """Carrega um NNEvaluator a partir de um checkpoint salvo.

        Compatível com checkpoints antigos (sem policy head): a policy head
        é inicializada aleatoriamente e será treinada a partir do zero.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint não encontrado: {path}")
        data = torch.load(path, map_location=device, weights_only=True)
        model = DamaNet(
            hidden_size=data.get("hidden_size", 256),
            n_blocks=data.get("n_blocks", 4),
        )
        has_policy = data.get("has_policy", False)
        if has_policy:
            model.load_state_dict(data["model_state"])
        else:
            # Checkpoint antigo: carrega só as chaves que existem (value head etc.)
            # A policy head fica com pesos aleatórios e será treinada do zero.
            model.load_state_dict(data["model_state"], strict=False)
            logger.info(
                "Checkpoint antigo detectado (sem policy head). "
                "Policy head inicializada aleatoriamente."
            )
        model.to(device)
        logger.info(
            "Modelo carregado de %s — %d parâmetros, device=%s",
            path, model.num_parameters, device,
        )
        return cls(model)

    @classmethod
    def new(
        cls,
        hidden_size: int = 256,
        n_blocks: int = 4,
        device: str = "cpu",
    ) -> "NNEvaluator":
        """Cria um NNEvaluator com pesos aleatórios (para iniciar treinamento)."""
        model = DamaNet(hidden_size=hidden_size, n_blocks=n_blocks)
        model.to(device)
        logger.info(
            "Novo modelo criado — %d parâmetros, device=%s",
            model.num_parameters, device,
        )
        return cls(model)

    def __repr__(self) -> str:
        return (
            f"NNEvaluator(hidden={self._model.hidden_size}, "
            f"blocks={self._model.n_blocks}, "
            f"params={self._model.num_parameters:,})"
        )

    # Permite verificar isinstance(ev, Evaluator) via Protocol
    def __class_getitem__(cls, item):  # pragma: no cover
        return cls
