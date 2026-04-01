"""
Monte Carlo Tree Search (MCTS) com PUCT — estilo AlphaZero.

Sem rollouts aleatórios: o valor das folhas vem diretamente do avaliador
(rede neural ou heurística). A política (priors) é uniforme enquanto não
há um cabeçalho de política na rede.

Fórmula PUCT (Polynomial Upper Confidence Trees):
    U(s,a) = Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))

onde:
    Q(s,a)   = valor médio estimado de (s,a)
    P(s,a)   = prior (uniforme por enquanto)
    N(s)     = visitas ao nó pai
    N(s,a)   = visitas à aresta (s,a)
    c_puct   = constante de exploração (padrão 1.5)

Convenção de valor: positivo = bom para o jogador atual (negamax).
O avaliador retorna perspectiva das brancas; convertemos internamente.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ..engine.movegen import generate_moves
from ..engine.position import Move, Position

if TYPE_CHECKING:
    from .evaluator import Evaluator

# Constante de exploração padrão
C_PUCT = 1.5

# Dirichlet noise nos filhos da raiz (estimula exploração durante treino)
DIRICHLET_ALPHA = 0.3
DIRICHLET_WEIGHT = 0.25


class MCTSNode:
    """Nó da árvore MCTS.

    Atributos:
        pos        : posição do tabuleiro neste nó
        parent     : nó pai (None para raiz)
        move       : lance que levou a este nó
        N          : número de visitas
        W          : soma acumulada dos valores (perspectiva do jogador atual)
        P          : prior (probabilidade de política)
        children   : dict move → MCTSNode (vazio até expandir)
        _expanded  : True após chamar expand()
        _terminal  : True se posição terminal (sem movimentos legais)
    """

    __slots__ = ("pos", "parent", "move", "N", "W", "P",
                 "children", "_expanded", "_terminal")

    def __init__(
        self,
        pos: Position,
        parent: MCTSNode | None = None,
        move: Move | None = None,
        prior: float = 1.0,
    ) -> None:
        self.pos = pos
        self.parent = parent
        self.move = move
        self.N: int = 0
        self.W: float = 0.0
        self.P: float = prior
        self.children: dict[Move, MCTSNode] = {}
        self._expanded: bool = False
        self._terminal: bool = False

    @property
    def Q(self) -> float:
        """Valor médio estimado (perspectiva do jogador atual)."""
        return self.W / self.N if self.N > 0 else 0.0

    def is_leaf(self) -> bool:
        return not self._expanded

    def expand(self, priors: dict[Move, float] | None = None) -> list[Move]:
        """Expande o nó criando filhos para todos os movimentos legais.

        Args:
            priors: mapa move → probabilidade (None = uniforme)

        Returns:
            lista de movimentos legais (vazia se terminal)
        """
        moves = generate_moves(self.pos)
        if not moves:
            self._terminal = True
            self._expanded = True
            return []

        if priors is None:
            p = 1.0 / len(moves)
            priors = {m: p for m in moves}

        for m in moves:
            child_pos = self.pos.apply_move(m)
            self.children[m] = MCTSNode(
                pos=child_pos,
                parent=self,
                move=m,
                prior=priors.get(m, 1.0 / len(moves)),
            )

        self._expanded = True
        return moves

    def best_child_puct(self, c_puct: float = C_PUCT) -> MCTSNode:
        """Seleciona o filho com maior valor PUCT."""
        sqrt_N = math.sqrt(self.N) if self.N > 0 else 1.0
        best_val = -math.inf
        best_child: MCTSNode | None = None

        for child in self.children.values():
            # Q do filho está na perspectiva do filho (adversário).
            # Negamos para ter perspectiva do jogador atual.
            q = -child.Q
            u = c_puct * child.P * sqrt_N / (1 + child.N)
            score = q + u
            if score > best_val:
                best_val = score
                best_child = child

        assert best_child is not None
        return best_child

    def backup(self, value: float) -> None:
        """Propaga o valor da folha até a raiz.

        O valor alterna de sinal a cada nível (perspectiva do jogador atual).
        """
        node: MCTSNode | None = self
        while node is not None:
            node.N += 1
            node.W += value
            value = -value          # alterna perspectiva a cada nível
            node = node.parent

    def visit_counts(self) -> dict[Move, int]:
        """Retorna {move: N} para todos os filhos."""
        return {m: c.N for m, c in self.children.items()}

    def __repr__(self) -> str:
        return f"MCTSNode(N={self.N}, Q={self.Q:.3f}, children={len(self.children)})"
