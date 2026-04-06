"""
Loop de treinamento AlphaZero-style para damas.

Ciclo por iteração:
  1. Self-play  → gera N partidas com o modelo atual, adiciona ao buffer
  2. Fit        → N_EPOCHS de gradient descent sobre mini-batches do buffer
  3. Checkpoint → salva modelo e buffer

Função de perda combinada:
  loss = value_loss + policy_weight * policy_loss

  value_loss  : MSE(valor_previsto, value_target)
                onde value_target = blend(MCTS_Q, outcome_final)

  policy_loss : cross-entropy entre logits da policy e visit counts MCTS
                Só é calculada para exemplos que têm policy (novos).
                Exemplos antigos (sem policy) contribuem apenas para value_loss.

O modelo prevê em [-1, +1]; os alvos também estão em [-1, +1].
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
        device   : 'cpu' ou 'cuda'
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

        self._champion_path = Path(self.cfg.checkpoint_dir) / "model_champion.pt"

        # Se não vai retomar, apaga o campeão antigo para não contaminar o novo treino
        if not resume and self._champion_path.exists():
            self._champion_path.unlink()
            logger.info("Campeão antigo removido (--no-resume): novo torneio será feito.")

        self._model, self._iteration = self._load_or_create_model(resume)
        self._optimizer = optim.Adam(
            self._model.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )
        self._scheduler = optim.lr_scheduler.ExponentialLR(
            self._optimizer, gamma=self.cfg.lr_decay
        )
        self._value_loss_fn = nn.MSELoss()

        # Restaura optimizer + scheduler se houver estado salvo
        self._load_optimizer_state(resume)

        self._buffer = self._load_or_create_buffer(resume)
        self._loss_history: list[float] = []

    # ------------------------------------------------------------------
    # Loop principal
    # ------------------------------------------------------------------

    def train(
        self,
        n_iterations: int | None = None,
        on_iteration: callable | None = None,
    ) -> None:
        """Executa o loop de treinamento."""
        total = n_iterations or self.cfg.n_iterations
        logger.info(
            "Iniciando treinamento: %d iterações, device=%s, modelo=%d params",
            total, self.device, self._model.num_parameters,
        )

        if self.cfg.arena_every > 0 and not self._champion_path.exists():
            self._init_champion()

        # Iteração final real (usada no dashboard)
        final_iteration = self._iteration + total

        for _ in range(total):
            self._iteration += 1
            t0 = time.time()

            stats = self._run_self_play()

            elapsed = time.time() - t0
            avg_loss = None

            if len(self._buffer) >= self.cfg.min_buffer_size:
                avg_loss = self._fit()
                self._loss_history.append(avg_loss)
                self._scheduler.step()
                logger.info(
                    "Iter %d/%d | erro=%.1f%% | lr=%.6f | buffer=%d | %.1fs",
                    self._iteration, final_iteration,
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

            if on_iteration is not None:
                on_iteration({
                    "iter":        self._iteration,
                    "total":       final_iteration,
                    "loss":        avg_loss,
                    "lr":          self._scheduler.get_last_lr()[0] if avg_loss else self.cfg.lr,
                    "buffer":      len(self._buffer),
                    "elapsed":     elapsed,
                    "wins_white":  stats.get("wins_white", 0),
                    "wins_black":  stats.get("wins_black", 0),
                    "draws":       stats.get("draws", 0),
                })

            if self._iteration % self.cfg.save_every == 0:
                self._save_checkpoint()

            if (self.cfg.arena_every > 0 and
                    self._iteration % self.cfg.arena_every == 0):
                self._run_arena()

        self._save_checkpoint(final=True)

    # ------------------------------------------------------------------
    # Self-play
    # ------------------------------------------------------------------

    def _run_self_play(self) -> dict:
        """Gera partidas com o modelo atual e insere no buffer."""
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
                td_lambda=self.cfg.value_td_lambda,
            )
        else:
            return run_parallel(
                n_games=self.cfg.n_self_play_games,
                checkpoint_path=str(tmp_path),
                buffer=self._buffer,
                n_workers=self.cfg.n_workers,
                ms_per_move=self.cfg.ms_per_move,
                c_puct=self.cfg.c_puct,
                td_lambda=self.cfg.value_td_lambda,
            )

    # ------------------------------------------------------------------
    # Gradient descent — value loss + policy loss
    # ------------------------------------------------------------------

    def _fit(self) -> float:
        """Roda N_EPOCHS de gradient descent. Retorna a perda média total."""
        self._model.train()
        total_loss = 0.0
        n_steps = 0

        for _ in range(self.cfg.n_epochs):
            encoded_np, values_np, policies_np = self._buffer.sample(self.cfg.batch_size)

            x        = torch.from_numpy(encoded_np).to(self.device)
            y_value  = torch.from_numpy(values_np).unsqueeze(1).to(self.device)

            self._optimizer.zero_grad()
            pred_value, pred_policy_logits = self._model(x)

            # --- Value loss (MSE) ---
            loss = self._value_loss_fn(pred_value, y_value)

            # --- Policy loss (cross-entropy vs visit counts MCTS) ---
            if policies_np is not None:
                y_policy = torch.from_numpy(policies_np).to(self.device)  # (B, 1024)

                # Só usa exemplos que têm policy (soma > 0)
                have_policy = y_policy.sum(dim=1) > 0  # (B,)

                if have_policy.any():
                    log_probs = F.log_softmax(
                        pred_policy_logits[have_policy], dim=-1
                    )
                    targets = y_policy[have_policy]
                    # KL: -sum(target * log_prob) — equivalente a cross-entropy
                    # com distribuição alvo densa (zeros em movimentos ilegais)
                    policy_loss = -(targets * log_probs).sum(dim=-1).mean()
                    loss = loss + self.cfg.policy_weight * policy_loss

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

    def _init_champion(self) -> None:
        """Define o campeão inicial a partir dos checkpoints desta sessão de treino.

        Só considera checkpoints compatíveis com a arquitetura atual (mesmo hidden_size
        e n_blocks). Checkpoints de treinos anteriores com arquitetura diferente são
        ignorados para evitar comparações injustas.

        Se não houver checkpoints compatíveis, usa o modelo atual como campeão base.
        """
        ckpt_dir = Path(self.cfg.checkpoint_dir)
        all_checkpoints = sorted(ckpt_dir.glob("model_iter*.pt"))

        # Filtra apenas checkpoints com mesma arquitetura do modelo atual
        compatible = []
        for ckpt in all_checkpoints:
            try:
                data = torch.load(ckpt, map_location="cpu", weights_only=True)
                if (data.get("hidden_size") == self.cfg.hidden_size and
                        data.get("n_blocks") == self.cfg.n_blocks):
                    compatible.append(ckpt)
            except Exception:
                pass

        if not compatible:
            # Sem checkpoints compatíveis: modelo atual vira campeão base
            NNEvaluator(self._model).save(self._champion_path)
            logger.info(
                "Campeão inicial: modelo atual (hidden=%d, blocks=%d) — sem checkpoints compatíveis.",
                self.cfg.hidden_size, self.cfg.n_blocks,
            )
            return

        logger.info(
            "Inicializando campeão via torneio de %d checkpoints compatíveis (hidden=%d, blocks=%d)...",
            len(compatible), self.cfg.hidden_size, self.cfg.n_blocks,
        )

        import shutil
        # Começa com o checkpoint mais recente como favorito
        shutil.copy2(compatible[-1], self._champion_path)
        logger.info("Campeão inicial: %s (mais recente)", compatible[-1].name)

        arena = Arena(
            n_games=self.cfg.arena_games,
            ms_per_move=self.cfg.arena_ms_per_move,
            min_win_rate=self.cfg.arena_min_win_rate,
        )

        # Desafia o mais recente com os anteriores (do mais velho para o penúltimo)
        for ckpt in reversed(compatible[:-1]):
            challenger = NNEvaluator.from_checkpoint(ckpt)
            champion = NNEvaluator.from_checkpoint(self._champion_path)
            result = arena.compare(challenger, champion)
            if result.promoted:
                shutil.copy2(ckpt, self._champion_path)
                logger.info(
                    "Torneio: %s promovido! (%.0f%%)", ckpt.name, result.win_rate * 100
                )
            else:
                logger.info(
                    "Torneio: %s eliminado (%.0f%%)", ckpt.name, result.win_rate * 100
                )

        logger.info("Campeão definido: %s", self._champion_path)

    def _run_arena(self) -> None:
        """Compara modelo atual contra campeão. Promove se ganhar."""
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
        """Salva modelo, optimizer, scheduler e buffer."""
        evaluator = NNEvaluator(self._model)

        ckpt_path = self.cfg.checkpoint_path(self._iteration)
        evaluator.save(ckpt_path)
        evaluator.save(self.cfg.latest_model_path())
        self._buffer.save(self.cfg.buffer_path)

        # Salva estado do optimizer e scheduler para resume preciso
        opt_path = Path(self.cfg.checkpoint_dir) / "optimizer_state.pt"
        torch.save({
            "optimizer": self._optimizer.state_dict(),
            "scheduler": self._scheduler.state_dict(),
            "iteration": self._iteration,
        }, opt_path)

        logger.info(
            "Checkpoint salvo: iter=%d, path=%s%s",
            self._iteration, ckpt_path,
            " (final)" if final else "",
        )

    def _load_or_create_model(self, resume: bool) -> tuple[DamaNet, int]:
        """Carrega o modelo mais recente ou cria um novo."""
        latest = self.cfg.latest_model_path()
        if resume and latest.exists():
            data = torch.load(latest, map_location=self.device, weights_only=True)
            model = DamaNet(
                hidden_size=data.get("hidden_size", self.cfg.hidden_size),
                n_blocks=data.get("n_blocks", self.cfg.n_blocks),
            )
            has_policy = data.get("has_policy", False)
            if has_policy:
                model.load_state_dict(data["model_state"])
            else:
                model.load_state_dict(data["model_state"], strict=False)
                logger.info(
                    "Checkpoint antigo (sem policy head). "
                    "Policy head inicializada aleatoriamente."
                )
            model.to(self.device)
            iteration = self._detect_last_iteration()
            logger.info("Modelo carregado: %s (iter=%d)", latest, iteration)
            return model, iteration

        model = DamaNet(
            hidden_size=self.cfg.hidden_size,
            n_blocks=self.cfg.n_blocks,
        )
        model.to(self.device)
        model.eval()
        logger.info("Novo modelo criado: %d parâmetros", model.num_parameters)
        return model, 0

    def _load_optimizer_state(self, resume: bool) -> None:
        """Restaura optimizer e scheduler do disco se existir e for compatível."""
        if not resume:
            return
        opt_path = Path(self.cfg.checkpoint_dir) / "optimizer_state.pt"
        if not opt_path.exists():
            # Sem estado salvo: calcula o LR correto e aplica diretamente
            # sem chamar scheduler.step() (evita warning do PyTorch)
            if self._iteration > 0:
                correct_lr = self.cfg.lr * (self.cfg.lr_decay ** self._iteration)
                for pg in self._optimizer.param_groups:
                    pg["lr"] = correct_lr
                self._scheduler.last_epoch = self._iteration
                logger.info(
                    "LR ajustado para iter %d → lr=%.6f",
                    self._iteration, correct_lr,
                )
            return
        try:
            state = torch.load(opt_path, map_location=self.device, weights_only=True)
            self._optimizer.load_state_dict(state["optimizer"])
            self._scheduler.load_state_dict(state["scheduler"])
            logger.info(
                "Optimizer e scheduler restaurados (iter salvo=%d, lr=%.6f)",
                state.get("iteration", "?"),
                self._scheduler.get_last_lr()[0],
            )
        except Exception as exc:
            logger.warning("Falha ao restaurar optimizer state (%s) — recalculando LR.", exc)
            correct_lr = self.cfg.lr * (self.cfg.lr_decay ** self._iteration)
            for pg in self._optimizer.param_groups:
                pg["lr"] = correct_lr
            self._scheduler.last_epoch = self._iteration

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
        last = checkpoints[-1].stem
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
