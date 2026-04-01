"""
Script de treinamento AlphaZero-style para damas.

Uso básico:
    python -m scripts.train

Opções:
    --iterations N    número de iterações (padrão: config padrão)
    --games N         partidas por iteração
    --ms N            ms por lance no self-play
    --workers N       processos paralelos (padrão: todos os cores)
    --device cpu|cuda dispositivo de treino
    --no-resume       ignora checkpoints existentes (começa do zero)
    --checkpoint-dir  diretório para salvar checkpoints (padrão: checkpoints/)

Exemplo de treino rápido para teste:
    python -m scripts.train --iterations 3 --games 4 --ms 200 --workers 1
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Garante que o root do projeto está no path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dama.training.config import TrainingConfig
from dama.training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Treina o modelo DamaNet com self-play AlphaZero-style"
    )
    p.add_argument("--iterations", type=int, default=None,
                   help="Número de iterações de treino")
    p.add_argument("--games", type=int, default=None,
                   help="Partidas de self-play por iteração")
    p.add_argument("--ms", type=int, default=None,
                   help="Milissegundos por lance no self-play")
    p.add_argument("--workers", type=int, default=None,
                   help="Número de processos paralelos (None = cpu_count)")
    p.add_argument("--device", type=str, default="cpu",
                   help="Dispositivo: 'cpu' ou 'cuda'")
    p.add_argument("--no-resume", action="store_true",
                   help="Ignora checkpoints e começa do zero")
    p.add_argument("--checkpoint-dir", type=str, default=None,
                   help="Diretório para checkpoints")
    p.add_argument("--hidden-size", type=int, default=None,
                   help="Tamanho das camadas ocultas da rede")
    p.add_argument("--n-blocks", type=int, default=None,
                   help="Número de blocos residuais")
    p.add_argument("--log-level", type=str, default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="Nível de log")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Monta config sobrescrevendo apenas os campos fornecidos
    cfg = TrainingConfig()
    if args.iterations is not None:
        cfg.n_iterations = args.iterations
    if args.games is not None:
        cfg.n_self_play_games = args.games
    if args.ms is not None:
        cfg.ms_per_move = args.ms
    if args.workers is not None:
        cfg.n_workers = args.workers
    if args.checkpoint_dir is not None:
        cfg.checkpoint_dir = args.checkpoint_dir
        cfg.buffer_path = str(Path(args.checkpoint_dir) / "replay_buffer.pkl")
    if args.hidden_size is not None:
        cfg.hidden_size = args.hidden_size
    if args.n_blocks is not None:
        cfg.n_blocks = args.n_blocks

    print(f"Configuração:")
    print(f"  iterações     : {cfg.n_iterations}")
    print(f"  partidas/iter : {cfg.n_self_play_games}")
    print(f"  ms/lance      : {cfg.ms_per_move}")
    print(f"  workers       : {cfg.n_workers or 'auto'}")
    print(f"  device        : {args.device}")
    print(f"  checkpoint_dir: {cfg.checkpoint_dir}")
    print(f"  hidden_size   : {cfg.hidden_size}")
    print(f"  n_blocks      : {cfg.n_blocks}")
    print()

    trainer = Trainer(
        config=cfg,
        device=args.device,
        resume=not args.no_resume,
    )
    trainer.train()


if __name__ == "__main__":
    main()
