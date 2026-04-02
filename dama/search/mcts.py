"""
Monte Carlo Tree Search (MCTS) estilo AlphaZero para damas brasileiras.

Usa PUCT para seleção e rede neural para avaliação + policy prior.
"""
from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from ..engine.movegen import generate_moves
from ..engine.position import Move, Position
from ..nn.encoding import (
    position_to_array,
    move_to_action_index,
    legal_moves_mask,
)

if TYPE_CHECKING:
    from ..nn.model import DamaNet

logger = logging.getLogger(__name__)

# Constante de exploração PUCT
C_PUCT = 1.5

# Ruído Dirichlet na raiz (para exploração durante treino)
DIRICHLET_ALPHA = 0.3
DIRICHLET_WEIGHT = 0.25


@dataclass
class MCTSNode:
    """Nó da árvore de busca MCTS."""
    position: Position
    parent: MCTSNode | None = None
    parent_move: Move | None = None

    # Estatísticas
    visit_count: int = 0
    value_sum: float = 0.0
    prior: float = 0.0

    # Filhos: move -> node
    children: dict[Move, MCTSNode] = field(default_factory=dict)
    is_expanded: bool = False

    @property
    def q_value(self) -> float:
        """Valor médio Q = W / N."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def ucb_score(self, parent_visits: int) -> float:
        """PUCT score: Q + c_puct * P * sqrt(N_parent) / (1 + N)."""
        exploration = C_PUCT * self.prior * math.sqrt(parent_visits) / (1 + self.visit_count)
        return self.q_value + exploration


class MCTS:
    """Motor MCTS com rede neural."""

    def __init__(
        self,
        model: DamaNet,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def _evaluate_position(
        self, pos: Position
    ) -> tuple[np.ndarray, float]:
        """
        Avalia posição com a NN.

        Returns:
            policy: array (1024,) com probabilidades (masked + softmax)
            value: float entre -1 e +1 do ponto de vista do jogador atual
        """
        arr = position_to_array(pos)
        tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        policy_logits, value = self.model(tensor)

        # Máscara de lances legais
        mask = legal_moves_mask(pos)
        logits = policy_logits.cpu().numpy()[0]

        # Aplica máscara: -inf nos ilegais
        logits[mask == 0] = -1e9

        # Softmax
        exp = np.exp(logits - logits.max())
        policy = exp / (exp.sum() + 1e-8)

        # Value do ponto de vista do jogador atual
        v = value.item()
        if not pos.turn_white:
            v = -v  # NN retorna do ponto de vista das brancas

        return policy, v

    def search(
        self,
        root_pos: Position,
        num_simulations: int,
        add_noise: bool = False,
        temperature: float = 1.0,
    ) -> tuple[Move, list[Move], list[int]]:
        """
        Executa MCTS e retorna o melhor lance.

        Args:
            root_pos: posição atual
            num_simulations: número de simulações
            add_noise: adicionar ruído Dirichlet na raiz (para treino)
            temperature: controla exploração na seleção final

        Returns:
            best_move: lance escolhido
            moves: lista de lances legais na raiz
            visit_counts: contagem de visitas de cada lance
        """
        root = MCTSNode(position=root_pos)
        self._expand(root)

        if not root.children:
            raise ValueError("Sem movimentos legais na posição raiz")

        # Ruído Dirichlet na raiz para exploração
        if add_noise and root.children:
            noise = np.random.dirichlet(
                [DIRICHLET_ALPHA] * len(root.children)
            )
            for i, child in enumerate(root.children.values()):
                child.prior = (
                    (1 - DIRICHLET_WEIGHT) * child.prior
                    + DIRICHLET_WEIGHT * noise[i]
                )

        # Simulações
        for _ in range(num_simulations):
            node = root
            path = [node]

            # 1. Seleção: desce pela árvore escolhendo UCB máximo
            while node.is_expanded and node.children:
                node = max(
                    node.children.values(),
                    key=lambda n: n.ucb_score(node.visit_count),
                )
                path.append(node)

            # 2. Avaliação
            if node.position.is_terminal():
                # Posição terminal: quem está jogando perdeu (sem peças)
                value = -1.0
            elif not node.is_expanded:
                # 3. Expansão + avaliação pela NN
                value = self._expand(node)
                value = -value  # Negação: o valor é do ponto de vista do nó filho
            else:
                value = 0.0

            # 4. Backup: propaga o valor pela árvore
            for i, n in enumerate(reversed(path)):
                # Alterna o sinal a cada nível
                n.visit_count += 1
                n.value_sum += value if i % 2 == 0 else -value

        # Seleciona lance baseado em visitas
        moves = list(root.children.keys())
        visit_counts = [root.children[m].visit_count for m in moves]

        if temperature == 0:
            # Guloso: escolhe o mais visitado
            best_idx = int(np.argmax(visit_counts))
        else:
            # Proporcional às visitas com temperatura
            counts_arr = np.array(visit_counts, dtype=np.float64)
            counts_arr = counts_arr ** (1.0 / temperature)
            probs = counts_arr / counts_arr.sum()
            best_idx = int(np.random.choice(len(moves), p=probs))

        return moves[best_idx], moves, visit_counts

    def _expand(self, node: MCTSNode) -> float:
        """Expande um nó: avalia com NN e cria filhos."""
        pos = node.position
        moves = generate_moves(pos)

        if not moves:
            node.is_expanded = True
            return -1.0  # Sem lances = derrota

        policy, value = self._evaluate_position(pos)

        for move in moves:
            action_idx = move_to_action_index(move)
            child_pos = pos.apply_move(move)
            child = MCTSNode(
                position=child_pos,
                parent=node,
                parent_move=move,
                prior=policy[action_idx],
            )
            node.children[move] = child

        node.is_expanded = True
        return value
