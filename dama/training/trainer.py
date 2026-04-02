"""
Loop principal de treinamento.

Alterna entre self-play e atualização de gradientes (estilo AlphaZero).
"""
from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..engine.movegen import generate_moves
from ..engine.position import Position
from ..nn.encoding import position_to_array
from ..nn.model import DamaNet
from ..search.evaluate import evaluate as hce_evaluate
from .arena import run_arena
from .config import TrainingConfig
from .replay_buffer import ReplayBuffer
from .self_play import TrainingExample, play_game

logger = logging.getLogger(__name__)


def _self_play_worker(
    model_state: dict,
    model_kwargs: dict,
    mcts_simulations: int,
    temperature_moves: int,
    num_games: int,
) -> list[TrainingExample]:
    """Worker para self-play em processo separado."""
    model = DamaNet(**model_kwargs)
    model.load_state_dict(model_state)
    model.eval()
    device = torch.device("cpu")

    examples: list[TrainingExample] = []
    for _ in range(num_games):
        game_examples = play_game(model, device, mcts_simulations, temperature_moves)
        examples.extend(game_examples)
    return examples


class Trainer:
    """Orquestrador do treinamento AlphaZero."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Cria diretórios
        Path(config.model_dir).mkdir(parents=True, exist_ok=True)
        Path(config.data_dir).mkdir(parents=True, exist_ok=True)

        # Modelo
        self.model_kwargs = {
            "num_residual_blocks": config.num_residual_blocks,
            "num_filters": config.num_filters,
        }
        self.model = DamaNet(**self.model_kwargs).to(self.device)

        # Otimizador
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # Scheduler: cosine annealing
        total_steps = config.num_iterations * config.training_steps_per_iteration
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_steps, eta_min=1e-5
        )

        # Replay buffer
        self.replay_buffer = ReplayBuffer(max_size=config.replay_buffer_size)

        # Log de progresso
        self.training_log: dict = {
            "current_iteration": 0,
            "total_games_played": 0,
            "total_positions_seen": 0,
            "history": [],
        }

    def train(self) -> None:
        """Loop principal de treinamento."""
        logger.info(
            "Iniciando treinamento | device=%s | %d iterações | %d jogos/iter",
            self.device, self.config.num_iterations, self.config.games_per_iteration,
        )

        # Bootstrap opcional: pré-treinar com HCE
        if self.training_log["total_games_played"] == 0:
            self._bootstrap()

        for iteration in range(1, self.config.num_iterations + 1):
            iter_start = time.monotonic()
            logger.info("=" * 60)
            logger.info("Iteração %d/%d", iteration, self.config.num_iterations)

            # 1. Self-play
            sp_start = time.monotonic()
            examples = self._run_self_play()
            self.replay_buffer.add(examples)
            sp_time = time.monotonic() - sp_start

            games_this_iter = self.config.games_per_iteration
            self.training_log["total_games_played"] += games_this_iter
            self.training_log["total_positions_seen"] += len(examples)

            logger.info(
                "Self-play: %d jogos, %d posições em %.1fs",
                games_this_iter, len(examples), sp_time,
            )

            # 2. Treinamento
            if len(self.replay_buffer) >= self.config.batch_size:
                tr_start = time.monotonic()
                avg_loss, avg_v_loss, avg_p_loss = self._train_steps()
                tr_time = time.monotonic() - tr_start
                logger.info(
                    "Treino: loss=%.4f (v=%.4f, p=%.4f) em %.1fs",
                    avg_loss, avg_v_loss, avg_p_loss, tr_time,
                )
            else:
                avg_loss = avg_v_loss = avg_p_loss = 0.0
                logger.info("Buffer pequeno (%d) — pulando treino", len(self.replay_buffer))

            # 3. Checkpoint
            self.training_log["current_iteration"] = iteration
            iter_time = time.monotonic() - iter_start

            self.training_log["history"].append({
                "iteration": iteration,
                "games": games_this_iter,
                "positions": len(examples),
                "total_loss": round(avg_loss, 4),
                "value_loss": round(avg_v_loss, 4),
                "policy_loss": round(avg_p_loss, 4),
                "buffer_size": len(self.replay_buffer),
                "time_seconds": round(iter_time, 1),
            })

            if iteration % self.config.checkpoint_interval == 0:
                self._save_checkpoint(f"checkpoint_iter_{iteration:04d}.pt")
                self._save_training_log()
                logger.info("Checkpoint salvo (iteração %d)", iteration)

            # Sempre salva o modelo mais recente
            self._save_checkpoint("latest.pt")

            logger.info("Iteração %d concluída em %.1fs", iteration, iter_time)

        # Salva modelo final
        self._save_checkpoint("best.pt")
        self._save_training_log()
        logger.info("Treinamento concluído! Modelo salvo em %s/best.pt", self.config.model_dir)

    def _run_self_play(self) -> list[TrainingExample]:
        """Gera jogos de self-play (paralelo via multiprocessing)."""
        self.model.eval()
        model_state = {k: v.cpu() for k, v in self.model.state_dict().items()}

        num_workers = min(self.config.num_workers, self.config.games_per_iteration)
        games_per_worker = self.config.games_per_iteration // num_workers
        remainder = self.config.games_per_iteration % num_workers

        all_examples: list[TrainingExample] = []

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = []
            for i in range(num_workers):
                n_games = games_per_worker + (1 if i < remainder else 0)
                if n_games == 0:
                    continue
                future = executor.submit(
                    _self_play_worker,
                    model_state,
                    self.model_kwargs,
                    self.config.mcts_simulations,
                    self.config.temperature_moves,
                    n_games,
                )
                futures.append(future)

            for future in as_completed(futures):
                try:
                    examples = future.result()
                    all_examples.extend(examples)
                except Exception as e:
                    logger.error("Erro no self-play worker: %s", e)

        return all_examples

    def _train_steps(self) -> tuple[float, float, float]:
        """Executa N passos de treinamento no replay buffer."""
        self.model.train()
        total_loss = 0.0
        total_v_loss = 0.0
        total_p_loss = 0.0

        for _ in range(self.config.training_steps_per_iteration):
            positions, policies, values = self.replay_buffer.sample(self.config.batch_size)

            pos_tensor = torch.from_numpy(positions).to(self.device)
            pol_tensor = torch.from_numpy(policies).to(self.device)
            val_tensor = torch.from_numpy(values).to(self.device)

            # Forward
            policy_logits, value_pred = self.model(pos_tensor)

            # Losses
            value_loss = F.mse_loss(value_pred, val_tensor)
            policy_loss = -(pol_tensor * F.log_softmax(policy_logits, dim=1)).sum(dim=1).mean()
            loss = value_loss + policy_loss

            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            total_v_loss += value_loss.item()
            total_p_loss += policy_loss.item()

        n = self.config.training_steps_per_iteration
        return total_loss / n, total_v_loss / n, total_p_loss / n

    def _bootstrap(self) -> None:
        """
        Bootstrap: pré-treina a NN para imitar a avaliação HCE.

        Gera posições aleatórias, avalia com HCE, e treina o value head.
        """
        logger.info("Bootstrap: gerando %d posições com HCE...", self.config.bootstrap_positions)

        examples: list[TrainingExample] = []
        pos = Position.initial()

        # Gera posições jogando lances aleatórios
        import random
        for _ in range(self.config.bootstrap_positions):
            moves = generate_moves(pos)
            if not moves or pos.is_terminal():
                pos = Position.initial()
                moves = generate_moves(pos)

            # Avalia com HCE e normaliza para [-1, +1]
            hce_score = hce_evaluate(pos)
            value = max(-1.0, min(1.0, hce_score / 10_000))

            # Policy uniforme sobre lances legais (sem MCTS no bootstrap)
            policy = np.zeros(1024, dtype=np.float32)
            for m in moves:
                from ..nn.encoding import move_to_action_index
                policy[move_to_action_index(m)] = 1.0 / len(moves)

            examples.append(TrainingExample(
                position_array=position_to_array(pos),
                policy_target=policy,
                value_target=value,
            ))

            # Joga lance aleatório para gerar próxima posição
            pos = pos.apply_move(random.choice(moves))

        self.replay_buffer.add(examples)
        logger.info("Bootstrap: %d posições geradas. Treinando...", len(examples))

        # Treina por alguns epochs
        self.model.train()
        for epoch in range(self.config.bootstrap_epochs):
            positions, policies, values = self.replay_buffer.sample(
                min(self.config.batch_size, len(self.replay_buffer))
            )
            pos_tensor = torch.from_numpy(positions).to(self.device)
            pol_tensor = torch.from_numpy(policies).to(self.device)
            val_tensor = torch.from_numpy(values).to(self.device)

            policy_logits, value_pred = self.model(pos_tensor)
            value_loss = F.mse_loss(value_pred, val_tensor)
            policy_loss = -(pol_tensor * F.log_softmax(policy_logits, dim=1)).sum(dim=1).mean()
            loss = value_loss + policy_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            logger.info("Bootstrap epoch %d/%d: loss=%.4f", epoch + 1, self.config.bootstrap_epochs, loss.item())

        self._save_checkpoint("bootstrap.pt")
        logger.info("Bootstrap concluído!")

    def _save_checkpoint(self, filename: str) -> None:
        """Salva checkpoint do modelo."""
        path = os.path.join(self.config.model_dir, filename)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "model_kwargs": self.model_kwargs,
            "training_log": self.training_log,
        }, path)

    def _save_training_log(self) -> None:
        """Salva log de progresso em JSON."""
        path = os.path.join(self.config.model_dir, "training_log.json")
        with open(path, "w") as f:
            json.dump(self.training_log, f, indent=2)
