"""
Protocolo de avaliação — camada de abstração entre o motor de busca e
a função de avaliação (heurística ou rede neural).

Qualquer avaliador deve implementar a interface Evaluator:
  • evaluate(pos)       → float  — avaliação de uma posição
  • evaluate_batch(...)→ list   — avaliação em lote (para NN com batching)

Convenção de sinal: positivo = vantagem das brancas,
                    negativo  = vantagem das pretas.
O motor de busca converte para perspectiva do jogador atual.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..engine.position import Position


@runtime_checkable
class Evaluator(Protocol):
    """Interface comum para avaliadores de posição."""

    def evaluate(self, pos: Position) -> float:
        """Avalia uma posição do ponto de vista das BRANCAS.

        Retorna:
            float positivo → vantagem das brancas
            float negativo → vantagem das pretas
            0.0            → posição equilibrada
        """
        ...

    def evaluate_batch(self, positions: list[Position]) -> list[float]:
        """Avalia uma lista de posições em lote.

        Implementação padrão: chama evaluate() sequencialmente.
        Avaliadores baseados em rede neural devem sobrescrever este método
        para aproveitar o processamento paralelo em GPU/CPU vetorizado.
        """
        return [self.evaluate(p) for p in positions]


class HeuristicEvaluator:
    """Avaliador heurístico — envolve a função evaluate() clássica.

    É o avaliador padrão do bot antes de qualquer rede neural ser treinada.
    Implementa a interface Evaluator sem herança explícita (duck typing).
    """

    def evaluate(self, pos: Position) -> float:
        from .evaluate import evaluate as _heuristic_eval
        return float(_heuristic_eval(pos))

    def evaluate_batch(self, positions: list[Position]) -> list[float]:
        from .evaluate import evaluate as _heuristic_eval
        return [float(_heuristic_eval(p)) for p in positions]

    def __repr__(self) -> str:
        return "HeuristicEvaluator()"
