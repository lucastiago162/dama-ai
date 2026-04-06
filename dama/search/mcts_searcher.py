"""
MCTSSearcher — motor de busca baseado em MCTS + avaliador neural.

Interface idêntica ao Searcher alfa-beta: recebe Position e time_limit_ms,
retorna o melhor Move. Pode ser trocado diretamente no game_loop.

Dois modos de seleção do lance final:
  - temperature=0  : escolhe o filho com mais visitas (modo torneio)
  - temperature>0  : amostra proporcional a N^(1/T) (modo treinamento)

Método adicional para self-play:
  search_and_stats(pos, time_ms) → (move, policy_dict, root_value_white)
    Retorna o lance escolhido, a distribuição de visitas normalizada e
    a estimativa de valor da posição na perspectiva das brancas.
    Usado pelo self-play para gerar alvos de treinamento ricos.
"""
from __future__ import annotations

import logging
import math
import time

import numpy as np

from ..engine.movegen import generate_moves
from ..engine.position import Move, Position
from ..neural.nn_evaluator import VALUE_SCALE
from .evaluator import Evaluator, HeuristicEvaluator
from .mcts import C_PUCT, DIRICHLET_ALPHA, DIRICHLET_WEIGHT, MCTSNode
from .opening_book import OpeningBook
from .tablebase import Tablebase

logger = logging.getLogger(__name__)


class MCTSSearcher:
    """Motor de busca MCTS com avaliação neural (ou heurística).

    Args:
        evaluator    : implementa Evaluator.evaluate() / evaluate_batch()
                       Se também tiver policy_priors(), usa como prior PUCT.
        tablebase    : tablebase de finais (opcional)
        c_puct       : constante de exploração PUCT
        add_noise    : adiciona ruído Dirichlet na raiz (ativar no treino)
        temperature  : temperatura para seleção do lance (0 = determinístico)
    """

    def __init__(
        self,
        evaluator: Evaluator | None = None,
        tablebase: Tablebase | None = None,
        c_puct: float = C_PUCT,
        add_noise: bool = False,
        temperature: float = 0.0,
    ) -> None:
        self._evaluator: Evaluator = evaluator or HeuristicEvaluator()
        self._tb = tablebase
        self._c_puct = c_puct
        self._add_noise = add_noise
        self._temperature = temperature
        self._book = OpeningBook()
        self._has_policy = hasattr(self._evaluator, "policy_priors")

    # ------------------------------------------------------------------
    # Interface pública
    # ------------------------------------------------------------------

    def search(self, pos: Position, time_limit_ms: int) -> Move:
        """Executa MCTS e retorna o melhor lance."""
        # Livro de abertura (resposta instantânea)
        book_move = self._book.lookup(pos)
        if book_move is not None:
            legal = generate_moves(pos)
            if book_move in legal:
                logger.info("MCTS livro de abertura: %s", book_move)
                return book_move

        moves = generate_moves(pos)
        if not moves:
            raise ValueError("Sem movimentos legais")
        if len(moves) == 1:
            return moves[0]

        root = self._run_mcts(pos, moves, time_limit_ms)
        move = self._select_move(root)

        visits = root.visit_counts()
        logger.info(
            "MCTS: %s (sims=%d, N=%d, Q=%.3f)",
            move, root.N,
            visits.get(move, 0),
            -root.children[move].Q if move in root.children else 0.0,
        )
        return move

    def search_and_stats(
        self,
        pos: Position,
        time_limit_ms: int,
    ) -> tuple[Move, dict[Move, float], float]:
        """Executa MCTS e retorna lance, política e valor da posição.

        Usado pelo self-play para gerar alvos de treinamento.

        Returns:
            move             : lance escolhido
            policy_dict      : {move: probabilidade} normalizada pelos visit counts
            root_value_white : estimativa de valor em perspectiva das brancas ∈ [-1,+1]
        """
        moves = generate_moves(pos)
        if not moves:
            raise ValueError("Sem movimentos legais")

        # Livro de abertura — consistente com search()
        book_move = self._book.lookup(pos)
        if book_move is not None and book_move in moves:
            policy = {book_move: 1.0}
            tensor_val = self._evaluator.evaluate(pos)
            root_value_white = max(-1.0, min(1.0, tensor_val / VALUE_SCALE))
            return book_move, policy, root_value_white

        if len(moves) == 1:
            # Único lance: política trivial; valor da posição via avaliador
            policy = {moves[0]: 1.0}
            tensor_val = self._evaluator.evaluate(pos)
            root_value_white = max(-1.0, min(1.0, tensor_val / VALUE_SCALE))
            return moves[0], policy, root_value_white

        root = self._run_mcts(pos, moves, time_limit_ms)
        move = self._select_move(root)

        # Política: distribuição de visitas normalizada
        visits = root.visit_counts()
        total = sum(visits.values()) or 1
        policy = {m: n / total for m, n in visits.items()}

        # Valor da raiz: Q do nó raiz (perspectiva do jogador atual) → brancas
        root_value = root.W / root.N if root.N > 0 else 0.0
        root_value = max(-1.0, min(1.0, root_value))
        root_value_white = root_value if pos.turn_white else -root_value

        return move, policy, root_value_white

    # ------------------------------------------------------------------
    # Núcleo do MCTS
    # ------------------------------------------------------------------

    def _run_mcts(self, pos: Position, moves: list[Move], time_limit_ms: int) -> MCTSNode:
        """Executa as simulações MCTS e retorna o nó raiz."""
        root = MCTSNode(pos)
        self._expand_node(root, moves)

        if self._add_noise:
            self._apply_dirichlet_noise(root)

        deadline = time.time() + time_limit_ms / 1000.0
        while time.time() < deadline:
            self._simulate(root)

        return root

    def _simulate(self, root: MCTSNode) -> None:
        """Uma iteração MCTS: seleção → expansão → avaliação → backup."""
        node = root

        # 1. Seleção: desce a árvore com PUCT até folha ou nó terminal
        while not node.is_leaf() and not node._terminal:
            node = node.best_child_puct(self._c_puct)

        # 2. Terminal: backup com resultado real
        if node._terminal:
            node.backup(-1.0)
            return

        # 3. Expansão
        moves = generate_moves(node.pos)
        self._expand_node(node, moves)

        # 4. Avaliação pela rede (ou heurística)
        value = self._evaluate_leaf(node)

        # 5. Backup
        node.backup(value)

    def _expand_node(self, node: MCTSNode, moves: list[Move] | None = None) -> None:
        """Expande um nó com priors da policy head (ou uniforme como fallback)."""
        if moves is None:
            moves = generate_moves(node.pos)

        if self._has_policy and moves:
            priors = self._evaluator.policy_priors(node.pos, moves)
        else:
            priors = None

        node.expand(priors=priors)

    def _evaluate_leaf(self, node: MCTSNode) -> float:
        """Avalia a posição de uma folha recém-expandida.

        Retorna valor na perspectiva do jogador ATUAL do nó (negamax).
        """
        if self._tb is not None:
            from .tablebase import WIN as TB_WIN, LOSS as TB_LOSS
            result = self._tb.probe(node.pos)
            if result is not None:
                if result == TB_WIN:
                    return 1.0
                if result == TB_LOSS:
                    return -1.0
                return 0.0

        raw = self._evaluator.evaluate(node.pos)
        value = raw / VALUE_SCALE
        value = max(-1.0, min(1.0, value))
        return value if node.pos.turn_white else -value

    # ------------------------------------------------------------------
    # Seleção final do lance
    # ------------------------------------------------------------------

    def _select_move(self, root: MCTSNode) -> Move:
        """Seleciona o lance final com base nas contagens de visita."""
        visits = root.visit_counts()
        if not visits:
            raise ValueError("Raiz sem filhos após busca")

        if self._temperature == 0:
            return max(visits, key=lambda m: visits[m])

        moves = list(visits.keys())
        counts = np.array([visits[m] for m in moves], dtype=np.float64)
        counts = counts ** (1.0 / self._temperature)
        probs = counts / counts.sum()
        idx = np.random.choice(len(moves), p=probs)
        return moves[idx]

    # ------------------------------------------------------------------
    # Ruído Dirichlet (exploração na raiz durante treino)
    # ------------------------------------------------------------------

    def _apply_dirichlet_noise(self, root: MCTSNode) -> None:
        """Adiciona ruído Dirichlet aos priors da raiz."""
        children = list(root.children.values())
        if not children:
            return
        noise = np.random.dirichlet([DIRICHLET_ALPHA] * len(children))
        for child, n in zip(children, noise):
            child.P = (1 - DIRICHLET_WEIGHT) * child.P + DIRICHLET_WEIGHT * n

    def __repr__(self) -> str:
        return (
            f"MCTSSearcher(evaluator={self._evaluator!r}, "
            f"c_puct={self._c_puct}, noise={self._add_noise}, "
            f"temperature={self._temperature}, policy={self._has_policy})"
        )
