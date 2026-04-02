"""
Wrapper que adapta a rede neural ao protocolo Evaluator.

Permite usar a NN como drop-in replacement no alpha-beta existente.
"""
from __future__ import annotations

import torch
import numpy as np

from ..engine.position import Position
from .encoding import position_to_array
from .model import DamaNet


class NNEvaluator:
    """
    Avaliador baseado em rede neural.

    Converte o output value da NN (tanh, -1 a +1) para escala de centipawns
    compatível com o alpha-beta existente.
    """

    def __init__(self, model: DamaNet, device: torch.device | None = None) -> None:
        self.model = model
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

    def __call__(self, pos: Position) -> int:
        """Retorna score do ponto de vista das brancas (escala centipawn)."""
        arr = position_to_array(pos)
        tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, value = self.model(tensor)
        # Escala: tanh [-1, +1] -> centipawns [-10000, +10000]
        return int(value.item() * 10_000)

    @classmethod
    def from_checkpoint(cls, path: str, device: torch.device | None = None) -> "NNEvaluator":
        """Carrega modelo de um checkpoint."""
        device = device or torch.device("cpu")
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model_kwargs = checkpoint.get("model_kwargs", {})
        model = DamaNet(**model_kwargs)
        model.load_state_dict(checkpoint["model_state_dict"])
        return cls(model, device)
