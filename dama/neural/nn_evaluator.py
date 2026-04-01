"""
NNEvaluator — avaliador baseado em rede neural.

Implementa a interface Evaluator (dama/search/evaluator.py) usando DamaNet.
O valor de saída da rede é em [-1, +1]; multiplicamos por VALUE_SCALE para
ficar na mesma grandeza do avaliador heurístico (~centenas/milhares de pontos).

Uso:
    from dama.neural.nn_evaluator import NNEvaluator
    evaluator = NNEvaluator.from_checkpoint("modelo.pt")
    searcher  = Searcher(tt, evaluator=evaluator)
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch

from ..engine.position import Position
from ..search.evaluator import Evaluator
from .encoding import position_to_tensor, positions_to_tensor
from .model import DamaNet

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
            value = self._model(tensor).item()
        return value * VALUE_SCALE

    def evaluate_batch(self, positions: list[Position]) -> list[float]:
        """Avalia em lote — muito mais eficiente que chamar evaluate() N vezes."""
        results: list[float] = []
        for start in range(0, len(positions), self._batch_size):
            batch = positions[start : start + self._batch_size]
            tensor = positions_to_tensor(batch).to(self._device)
            with torch.no_grad():
                values = self._model(tensor).squeeze(1).tolist()
            results.extend(v * VALUE_SCALE for v in values)
        return results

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
        }, path)
        logger.info("Modelo salvo em %s (%d parâmetros)", path, self._model.num_parameters)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> "NNEvaluator":
        """Carrega um NNEvaluator a partir de um checkpoint salvo."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint não encontrado: {path}")
        data = torch.load(path, map_location=device, weights_only=True)
        model = DamaNet(
            hidden_size=data.get("hidden_size", 256),
            n_blocks=data.get("n_blocks", 4),
        )
        model.load_state_dict(data["model_state"])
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
