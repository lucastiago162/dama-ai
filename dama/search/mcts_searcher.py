"""
MCTSSearcher — motor de busca baseado em MCTS + avaliador neural.

Interface idêntica ao Searcher alfa-beta: recebe Position e time_limit_ms,
retorna o melhor Move. Pode ser trocado diretamente no game_loop.

Dois modos de seleção do lance final:
  - temperature=0  : escolhe o filho com mais visitas (modo torneio)
  - temperature>0  : amostra proporcional a N^(1/T) (modo treinamento)
"""
from __future__ import annotations

import logging
import math
import time

import numpy as np

from ..engine.movegen import generate_moves
from ..engine.position import Move, Position
from .evaluator import Evaluator, HeuristicEvaluator
from .mcts import C_PUCT, DIRICHLET_ALPHA, DIRICHLET_WEIGHT, MCTSNode
from .opening_book import OpeningBook
from .tablebase import Tablebase

logger = logging.getLogger(__name__)


class MCTSSearcher:
    """Motor de busca MCTS com avaliação neural (ou heurística).

    Args:
        evaluator    : implementa Evaluator.evaluate() / evaluate_batch()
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

    # ------------------------------------------------------------------
    # Interface pública
    # ------------------------------------------------------------------

    def search(self, pos: Position, time_limit_ms: int) -> Move:
        """Executa MCTS e retorna o melhor lance.

        Args:
            pos           : posição atual
            time_limit_ms : orçamento de tempo em milissegundos
        """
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

        root = MCTSNode(pos)
        self._expand_node(root)

        if self._add_noise:
            self._apply_dirichlet_noise(root)

        deadline = time.time() + time_limit_ms / 1000.0
        simulations = 0

        while time.time() < deadline:
            self._simulate(root)
            simulations += 1

        move = self._select_move(root)
        visits = root.visit_counts()
        logger.info(
            "MCTS: %s (sims=%d, N=%d, Q=%.3f)",
            move, simulations,
            visits.get(move, 0),
            -root.children[move].Q if move in root.children else 0.0,
        )
        return move

    # ------------------------------------------------------------------
    # Inferência de política para treinamento (retorna distribuição)
    # ------------------------------------------------------------------

    def policy_vector(self, pos: Position, time_limit_ms: int) -> dict[Move, float]:
        """Executa MCTS e retorna distribuição de visitas normalizada.

        Usado pelo self-play para gerar alvos de treinamento.
        Retorna {move: probabilidade} para todos os movimentos legais.
        """
        moves = generate_moves(pos)
        if not moves:
            return {}
        if len(moves) == 1:
            return {moves[0]: 1.0}

        root = MCTSNode(pos)
        self._expand_node(root)

        if self._add_noise:
            self._apply_dirichlet_noise(root)

        deadline = time.time() + time_limit_ms / 1000.0
        while time.time() < deadline:
            self._simulate(root)

        visits = root.visit_counts()
        total = sum(visits.values()) or 1
        return {m: n / total for m, n in visits.items()}

    # ------------------------------------------------------------------
    # Núcleo do MCTS
    # ------------------------------------------------------------------

    def _simulate(self, root: MCTSNode) -> None:
        """Uma iteração MCTS: seleção → expansão → avaliação → backup."""
        node = root

        # 1. Seleção: desce a árvore com PUCT até folha ou nó terminal
        while not node.is_leaf() and not node._terminal:
            node = node.best_child_puct(self._c_puct)

        # 2. Terminal: backup com resultado real
        if node._terminal:
            # Sem movimentos → quem chegou aqui perdeu
            node.backup(-1.0)
            return

        # 3. Expansão
        self._expand_node(node)

        # 4. Avaliação pela rede (ou heurística)
        value = self._evaluate_leaf(node)

        # 5. Backup
        node.backup(value)

    def _expand_node(self, node: MCTSNode) -> None:
        """Expande um nó com prior uniforme."""
        node.expand(priors=None)

    def _evaluate_leaf(self, node: MCTSNode) -> float:
        """Avalia a posição de uma folha recém-expandida.

        Retorna valor na perspectiva do jogador ATUAL do nó
        (negamax: positivo = bom para quem vai jogar aqui).
        """
        # Tablebase tem prioridade máxima
        if self._tb is not None:
            from .tablebase import WIN as TB_WIN, LOSS as TB_LOSS
            result = self._tb.probe(node.pos)
            if result is not None:
                if result == TB_WIN:
                    return 1.0
                if result == TB_LOSS:
                    return -1.0
                return 0.0  # empate

        # Avaliador (NN ou heurístico) — perspectiva das BRANCAS
        raw = self._evaluator.evaluate(node.pos)

        # Converte para perspectiva do jogador atual
        # O avaliador retorna em escala heurística; normalizamos para [-1, 1]
        from ..neural.nn_evaluator import VALUE_SCALE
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
            # Modo torneio: move com mais visitas
            return max(visits, key=lambda m: visits[m])

        # Modo treino: amostragem proporcional a N^(1/T)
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
            f"temperature={self._temperature})"
        )
