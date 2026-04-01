"""
Script de arena — compara dois modelos e decide qual promover.

Uso:
    python -m scripts.arena --challenger checkpoints/model_iter0050.pt \\
                            --champion   checkpoints/model_latest.pt

    # Para promover automaticamente se ganhar:
    python -m scripts.arena --challenger checkpoints/model_iter0050.pt \\
                            --champion   checkpoints/model_latest.pt \\
                            --promote

Opções:
    --challenger PATH  caminho do modelo desafiante
    --champion   PATH  caminho do modelo atual (padrão: model_latest.pt)
    --games N          número de partidas (padrão: 20)
    --ms N             ms por lance (padrão: 500)
    --win-rate F       taxa mínima para promoção (padrão: 0.55)
    --promote          copia challenger → model_latest.pt se promovido
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dama.neural.nn_evaluator import NNEvaluator
from dama.training.arena import Arena


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Arena: compara dois modelos DamaNet"
    )
    p.add_argument("--challenger", required=True,
                   help="Caminho do modelo desafiante")
    p.add_argument("--champion", default=None,
                   help="Caminho do modelo campeão (padrão: checkpoints/model_latest.pt)")
    p.add_argument("--games", type=int, default=20,
                   help="Número de partidas")
    p.add_argument("--ms", type=int, default=500,
                   help="Milissegundos por lance")
    p.add_argument("--win-rate", type=float, default=0.55,
                   help="Taxa mínima de vitória para promoção")
    p.add_argument("--promote", action="store_true",
                   help="Copia challenger → model_latest.pt se promovido")
    p.add_argument("--device", default="cpu",
                   help="Dispositivo: cpu ou cuda")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    challenger_path = Path(args.challenger)
    champion_path = Path(args.champion) if args.champion else Path("checkpoints/model_latest.pt")

    if not challenger_path.exists():
        print(f"ERRO: challenger não encontrado: {challenger_path}")
        sys.exit(1)
    if not champion_path.exists():
        print(f"ERRO: champion não encontrado: {champion_path}")
        sys.exit(1)

    print(f"Challenger : {challenger_path}")
    print(f"Champion   : {champion_path}")
    print(f"Partidas   : {args.games}")
    print(f"ms/lance   : {args.ms}")
    print(f"Win rate   : {args.win_rate:.0%}")
    print()

    challenger = NNEvaluator.from_checkpoint(challenger_path, device=args.device)
    champion   = NNEvaluator.from_checkpoint(champion_path,   device=args.device)

    arena = Arena(
        n_games=args.games,
        ms_per_move=args.ms,
        min_win_rate=args.win_rate,
    )
    result = arena.compare(challenger, champion)

    print()
    print(f"Resultado: {result}")

    if result.promoted and args.promote:
        dest = champion_path
        shutil.copy2(challenger_path, dest)
        print(f"Challenger copiado → {dest}")


if __name__ == "__main__":
    main()
