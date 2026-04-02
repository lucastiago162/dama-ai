"""
Configuração de hiperparâmetros do treinamento.
"""
from __future__ import annotations

from pydantic_settings import BaseSettings


class TrainingConfig(BaseSettings):
    # Arquitetura da rede
    num_residual_blocks: int = 6
    num_filters: int = 64

    # Self-play
    num_iterations: int = 100
    games_per_iteration: int = 50
    mcts_simulations: int = 200
    temperature_moves: int = 15

    # Paralelismo (self-play)
    num_workers: int = 20

    # Treinamento
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    training_steps_per_iteration: int = 100

    # Replay buffer
    replay_buffer_size: int = 50_000

    # Checkpoints
    model_dir: str = "models"
    data_dir: str = "data/self_play"
    checkpoint_interval: int = 10  # salva a cada N iterações

    # Bootstrap (pré-treino com HCE)
    bootstrap_positions: int = 100_000
    bootstrap_epochs: int = 10

    # Arena (avaliação)
    arena_games: int = 40
    arena_win_threshold: float = 0.55  # 55% para promover modelo

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "env_prefix": "TRAIN_"}
