"""
Ponto de entrada para treinamento via self-play.

Uso:
    python scripts/train.py
    python scripts/train.py --iterations 200 --games 100 --sims 400
    python scripts/train.py --workers 20 --lr 0.001
"""
from __future__ import annotations

import argparse
import logging
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Treino AlphaZero para damas brasileiras")
    parser.add_argument("--iterations", type=int, default=None, help="Número de iterações")
    parser.add_argument("--games",      type=int, default=None, help="Jogos por iteração")
    parser.add_argument("--sims",       type=int, default=None, help="Simulações MCTS por lance")
    parser.add_argument("--workers",    type=int, default=None, help="Workers paralelos")
    parser.add_argument("--batch-size", type=int, default=None, help="Tamanho do batch")
    parser.add_argument("--lr",         type=float, default=None, help="Learning rate")
    parser.add_argument("--blocks",     type=int, default=None, help="Blocos residuais")
    parser.add_argument("--filters",    type=int, default=None, help="Filtros por camada")
    parser.add_argument("--model-dir",  default=None, help="Diretório dos modelos")
    parser.add_argument("--resume",     default=None, help="Checkpoint para continuar treino")
    parser.add_argument("--log",        default="INFO", help="Nível de log")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        stream=sys.stdout,
    )

    from dama.training.config import TrainingConfig
    from dama.training.trainer import Trainer

    overrides: dict = {}
    if args.iterations is not None:
        overrides["num_iterations"] = args.iterations
    if args.games is not None:
        overrides["games_per_iteration"] = args.games
    if args.sims is not None:
        overrides["mcts_simulations"] = args.sims
    if args.workers is not None:
        overrides["num_workers"] = args.workers
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.lr is not None:
        overrides["learning_rate"] = args.lr
    if args.blocks is not None:
        overrides["num_residual_blocks"] = args.blocks
    if args.filters is not None:
        overrides["num_filters"] = args.filters
    if args.model_dir is not None:
        overrides["model_dir"] = args.model_dir

    config = TrainingConfig(**overrides)
    trainer = Trainer(config)

    # Retomar de checkpoint
    if args.resume:
        import torch
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        trainer.model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "training_log" in checkpoint:
            trainer.training_log = checkpoint["training_log"]
        logging.info("Retomando de %s (iteração %d)",
                     args.resume, trainer.training_log.get("current_iteration", 0))

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTreinamento interrompido. Salvando checkpoint...")
        trainer._save_checkpoint("interrupted.pt")
        trainer._save_training_log()
        print("Checkpoint salvo em models/interrupted.pt")


if __name__ == "__main__":
    main()
