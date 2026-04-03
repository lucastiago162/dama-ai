"""
Loop de treinamento AlphaZero-style para damas.

Ciclo por iteração:
  1. Self-play  → gera N partidas com o modelo atual, adiciona ao buffer
  2. Fit        → N_EPOCHS de gradient descent sobre mini-batches do buffer
  3. Checkpoint → salva modelo e buffer

Função de perda: MSE entre valor previsto (tanh) e resultado real (±1 / 0).
O modelo prevê em [-1, +1]; os alvos também estão em [-1, +1].
Não há escala — VALUE_SCALE é apenas para interface com o alfa-beta.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ..neural.model import DamaNet
from ..neural.nn_evaluator import NNEvaluator
from .arena import Arena
from .config import TrainingConfig
from .replay_buffer import ReplayBuffer
from .self_play import run_parallel, run_sequential

logger = logging.getLogger(__name__)


class Trainer:
    """Orquestra o loop completo de treinamento.

    Args:
        config   : hiperparâmetros
        device   : 'cpu' ou 'cuda' (Xeon usa 'cpu')
        resume   : se True, tenta carregar checkpoint e buffer existentes
    """

    def __init__(
        self,
        config: TrainingConfig | None = None,
        device: str = "cpu",
        resume: bool = True,
    ) -> None:
        self.cfg = config or TrainingConfig()
        self.device = device
        self._iteration = 0

        # Modelo e otimizador
        self._model, self._iteration = self._load_or_create_model(resume)
        self._optimizer = optim.Adam(
            self._model.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )
        self._scheduler = optim.lr_scheduler.ExponentialLR(
            self._optimizer, gamma=self.cfg.lr_decay
        )
        self._loss_fn = nn.MSELoss()

        # Replay buffer
        self._buffer = self._load_or_create_buffer(resume)

        # Histórico de perdas
        self._loss_history: list[float] = []

        # Campeão atual (para arena automática)
        self._champion_path = Path(self.cfg.checkpoint_dir) / "model_champion.pt"

    # ------------------------------------------------------------------
    # Loop principal
    # ------------------------------------------------------------------

    def train(
        self,
        n_iterations: int | None = None,
        on_iteration: callable | None = None,
    ) -> None:
        """Executa o loop de treinamento.

        Args:
            n_iterations  : quantas iterações rodar (None = cfg.n_iterations)
            on_iteration  : callback chamado ao fim de cada iteração com um dict:
                            {iter, total, loss, lr, buffer, elapsed,
                             wins_white, wins_black, draws}
        """
        total = n_iterations or self.cfg.n_iterations
        logger.info(
            "Iniciando treinamento: %d iterações, device=%s, modelo=%d params",
            total, self.device, self._model.num_parameters,
        )

        for _ in range(total):
            self._iteration += 1
            t0 = time.time()

            # 1. Self-play
            stats = self._run_self_play()

            elapsed = time.time() - t0
            avg_loss = None

            # 2. Treinamento da rede
            if len(self._buffer) >= self.cfg.min_buffer_size:
                avg_loss = self._fit()
                self._loss_history.append(avg_loss)
                self._scheduler.step()
                logger.info(
                    "Iter %d/%d | erro=%.1f%% | lr=%.6f | buffer=%d | %.1fs",
                    self._iteration, self._iteration + total - 1,
                    avg_loss * 100,
                    self._scheduler.get_last_lr()[0],
                    len(self._buffer),
                    elapsed,
                )
            else:
                logger.info(
                    "Iter %d | buffer=%d (aguardando %d exemplos para treinar)",
                    self._iteration, len(self._buffer), self.cfg.min_buffer_size,
                )

            # 3. Callback do dashboard
            if on_iteration is not None:
                on_iteration({
                    "iter":        self._iteration,
                    "total":       self._iteration + total - 1,
                    "loss":        avg_loss,
                    "lr":          self._scheduler.get_last_lr()[0] if avg_loss else self.cfg.lr,
                    "buffer":      len(self._buffer),
                    "elapsed":     elapsed,
                    "wins_white":  stats.get("wins_white", 0),
                    "wins_black":  stats.get("wins_black", 0),
                    "draws":       stats.get("draws", 0),
                })

            # 4. Checkpoint
            if self._iteration % self.cfg.save_every == 0:
                self._save_checkpoint()

            # 5. Arena automática
            if (self.cfg.arena_every > 0 and
                    self._iteration % self.cfg.arena_every == 0):
                self._run_arena()

        # Salva ao final
        self._save_checkpoint(final=True)

    # ------------------------------------------------------------------
    # Self-play
    # ------------------------------------------------------------------

    def _run_self_play(self) -> dict:
        """Gera partidas com o modelo atual e insere no buffer."""
        # Salva modelo temporário para os workers (multiprocessing não serializa objetos)
        tmp_path = Path(self.cfg.checkpoint_dir) / "_tmp_selfplay.pt"
        evaluator = NNEvaluator(self._model)
        evaluator.save(tmp_path)

        logger.info(
            "Self-play iter %d: %d partidas...",
            self._iteration, self.cfg.n_self_play_games,
        )

        if self.cfg.n_workers == 1:
            return run_sequential(
                n_games=self.cfg.n_self_play_games,
                evaluator=NNEvaluator.from_checkpoint(tmp_path),
                buffer=self._buffer,
                ms_per_move=self.cfg.ms_per_move,
                c_puct=self.cfg.c_puct,
            )
        else:
            return run_parallel(
                n_games=self.cfg.n_self_play_games,
                checkpoint_path=str(tmp_path),
                buffer=self._buffer,
                n_workers=self.cfg.n_workers,
                ms_per_move=self.cfg.ms_per_move,
                c_puct=self.cfg.c_puct,
            )

    # ------------------------------------------------------------------
    # Gradient descent
    # ------------------------------------------------------------------

    def _fit(self) -> float:
        """Roda N_EPOCHS de gradient descent. Retorna a perda média."""
        self._model.train()
        total_loss = 0.0
        n_steps = 0

        for epoch in range(self.cfg.n_epochs):
            encoded_np, values_np = self._buffer.sample(self.cfg.batch_size)

            x = torch.from_numpy(encoded_np).to(self.device)
            y = torch.from_numpy(values_np).unsqueeze(1).to(self.device)

            self._optimizer.zero_grad()
            pred = self._model(x)
            loss = self._loss_fn(pred, y)
            loss.backward()

            if self.cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(
                    self._model.parameters(), self.cfg.grad_clip
                )

            self._optimizer.step()
            total_loss += loss.item()
            n_steps += 1

        self._model.eval()
        return total_loss / n_steps

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------

    def _run_arena(self) -> None:
        """Compara modelo atual contra campeão. Promove se ganhar."""
        # Se não há campeão ainda, o atual vira o campeão
        if not self._champion_path.exists():
            NNEvaluator(self._model).save(self._champion_path)
            logger.info("Arena iter %d: campeão inicial salvo.", self._iteration)
            return

        challenger = NNEvaluator(self._model)
        champion = NNEvaluator.from_checkpoint(self._champion_path)

        arena = Arena(
            n_games=self.cfg.arena_games,
            ms_per_move=self.cfg.arena_ms_per_move,
            min_win_rate=self.cfg.arena_min_win_rate,
        )
        result = arena.compare(challenger, champion)

        if result.promoted:
            NNEvaluator(self._model).save(self._champion_path)
            logger.info(
                "Arena iter %d: PROMOVIDO! %.0f%% (%dV/%dE/%dD) → novo campeão salvo.",
                self._iteration, result.win_rate * 100,
                result.wins_challenger, result.draws, result.wins_champion,
            )
        else:
            logger.info(
                "Arena iter %d: mantém campeão. %.0f%% (%dV/%dE/%dD)",
                self._iteration, result.win_rate * 100,
                result.wins_challenger, result.draws, result.wins_champion,
            )

    def _save_checkpoint(self, final: bool = False) -> None:
        """Salva modelo e buffer."""
        evaluator = NNEvaluator(self._model)

        # Checkpoint numerado
        ckpt_path = self.cfg.checkpoint_path(self._iteration)
        evaluator.save(ckpt_path)

        # Atalho "latest"
        evaluator.save(self.cfg.latest_model_path())

        # Buffer
        self._buffer.save(self.cfg.buffer_path)

        logger.info(
            "Checkpoint salvo: iter=%d, path=%s%s",
            self._iteration, ckpt_path,
            " (final)" if final else "",
        )

    def _load_or_create_model(self, resume: bool) -> tuple[DamaNet, int]:
        """Carrega o modelo mais recente ou cria um novo."""
        latest = self.cfg.latest_model_path()
        if resume and latest.exists():
            import torch
            data = torch.load(latest, map_location=self.device, weights_only=True)
            model = DamaNet(
                hidden_size=data.get("hidden_size", self.cfg.hidden_size),
                n_blocks=data.get("n_blocks", self.cfg.n_blocks),
            )
            model.load_state_dict(data["model_state"])
            model.to(self.device)
            # Detecta iteração pelo nome do checkpoint mais recente
            iteration = self._detect_last_iteration()
            logger.info(
                "Modelo carregado: %s (iter=%d)", latest, iteration
            )
            return model, iteration

        model = DamaNet(
            hidden_size=self.cfg.hidden_size,
            n_blocks=self.cfg.n_blocks,
        )
        model.to(self.device)
        model.eval()
        logger.info("Novo modelo criado: %d parâmetros", model.num_parameters)
        return model, 0

    def _load_or_create_buffer(self, resume: bool) -> ReplayBuffer:
        buf_path = Path(self.cfg.buffer_path)
        if resume and buf_path.exists():
            return ReplayBuffer.load(buf_path, max_size=self.cfg.buffer_max_size)
        return ReplayBuffer(max_size=self.cfg.buffer_max_size)

    def _detect_last_iteration(self) -> int:
        """Detecta o número da última iteração pelos checkpoints salvos."""
        ckpt_dir = Path(self.cfg.checkpoint_dir)
        checkpoints = sorted(ckpt_dir.glob("model_iter*.pt"))
        if not checkpoints:
            return 0
        last = checkpoints[-1].stem  # "model_iter0042"
        try:
            return int(last.replace("model_iter", ""))
        except ValueError:
            return 0

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------

    @property
    def model(self) -> DamaNet:
        return self._model

    @property
    def evaluator(self) -> NNEvaluator:
        return NNEvaluator(self._model)

    def loss_history(self) -> list[float]:
        return list(self._loss_history)
