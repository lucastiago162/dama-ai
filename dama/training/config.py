"""
Configuração do loop de treinamento.

Todos os hiperparâmetros em um único lugar — fácil de ajustar e versionar.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainingConfig:
    """Hiperparâmetros do pipeline de treinamento.

    Self-play:
        n_iterations      : número de ciclos treino (self-play → fit → salva)
        n_self_play_games : partidas geradas por iteração
        ms_per_move       : tempo MCTS por lance em ms (mais tempo = dados melhores)
        n_workers         : processos paralelos (None = todos os cores)
        c_puct            : constante de exploração PUCT
        value_td_lambda   : blend do value target (0=só MCTS Q, 1=só outcome final)
                            0.5 reduz ruído mantendo sinal do resultado real

    Rede neural:
        hidden_size       : largura das camadas ocultas
        n_blocks          : número de blocos residuais

    Treinamento:
        batch_size        : tamanho do mini-batch
        n_epochs          : épocas de gradient descent por iteração
        lr                : learning rate inicial
        lr_decay          : fator de decaimento do lr por iteração
        weight_decay      : L2 regularização
        grad_clip         : clipping do gradiente (0 = desativado)
        min_buffer_size   : exemplos mínimos no buffer antes de treinar
        policy_weight     : peso da policy loss em relação à value loss

    Replay buffer:
        buffer_max_size   : capacidade máxima do buffer

    Persistência:
        checkpoint_dir    : diretório para salvar checkpoints
        buffer_path       : caminho do replay buffer persistido
        save_every        : salva checkpoint a cada N iterações

    Arena:
        arena_every       : roda arena a cada N iterações (0 = desativado)
        arena_games       : partidas por arena
        arena_ms_per_move : ms por lance na arena
        arena_min_win_rate: taxa mínima para promover o desafiante
    """

    # Self-play
    n_iterations: int = 100
    n_self_play_games: int = 100        # era 50 — mais dados por iteração
    ms_per_move: int = 800              # era 400 — MCTS mais profundo = dados melhores
    n_workers: int | None = None        # None = cpu_count()
    c_puct: float = 1.5
    value_td_lambda: float = 0.75       # blend MCTS Q (0) ↔ outcome final (1)

    # Rede neural
    hidden_size: int = 256
    n_blocks: int = 4

    # Treinamento
    batch_size: int = 512
    n_epochs: int = 20                  # era 10 — mais atualização por iteração
    lr: float = 1e-4
    lr_decay: float = 0.9999
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    min_buffer_size: int = 1_000
    policy_weight: float = 0.1          # peso da policy loss vs value loss

    # Replay buffer
    buffer_max_size: int = 500_000

    # Persistência
    checkpoint_dir: str = "checkpoints_v2"
    buffer_path: str = "checkpoints_v2/replay_buffer.pkl"
    save_every: int = 5

    # Arena automática
    arena_every: int = 25
    arena_games: int = 20
    arena_ms_per_move: int = 300
    arena_min_win_rate: float = 0.55

    def checkpoint_path(self, iteration: int) -> Path:
        return Path(self.checkpoint_dir) / f"model_iter{iteration:04d}.pt"

    def best_model_path(self) -> Path:
        return Path(self.checkpoint_dir) / "model_best.pt"

    def latest_model_path(self) -> Path:
        return Path(self.checkpoint_dir) / "model_latest.pt"
