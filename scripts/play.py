"""
Ponto de entrada principal do bot.

Uso:
    python scripts/play.py --url https://lidraughts.org/abc123 --time 5000
    python scripts/play.py --help
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Bot de damas brasileiras")
    parser.add_argument("--url",      default=None,  help="URL do jogo")
    parser.add_argument("--time",     type=int, default=None, help="Tempo por jogada (ms)")
    parser.add_argument("--headless", action="store_true",    help="Modo invisível")
    parser.add_argument("--tt-mb",    type=int, default=None, help="Tamanho da TT em MB")
    parser.add_argument("--log",      default=None,  help="Nível de log (DEBUG/INFO/WARNING)")
    parser.add_argument("--engine",   default=None,  choices=["alphabeta", "mcts"],
                        help="Motor: alphabeta (clássico) ou mcts (IA neural)")
    parser.add_argument("--model",    default=None,  help="Caminho do modelo .pt ou .onnx")
    parser.add_argument("--sims",     type=int, default=None, help="Simulações MCTS por lance")
    args = parser.parse_args()

    # Carrega configuração base (env / .env)
    from dama.bot.config import Config

    overrides: dict = {}
    if args.url:
        overrides["url"] = args.url
    if args.time is not None:
        overrides["move_time_ms"] = args.time
    if args.headless:
        overrides["headless"] = True
    if args.tt_mb is not None:
        overrides["tt_size_mb"] = args.tt_mb
    if args.log:
        overrides["log_level"] = args.log.upper()
    if args.engine:
        overrides["engine"] = args.engine
    if args.model:
        overrides["model_path"] = args.model
    if args.sims is not None:
        overrides["mcts_simulations"] = args.sims

    config = Config(**overrides)

    logging.basicConfig(
        level=getattr(logging, config.log_level, logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        stream=sys.stdout,
    )

    from dama.bot.game_loop import run

    try:
        asyncio.run(run(config))
    except KeyboardInterrupt:
        print("\nBot interrompido pelo usuário.")


if __name__ == "__main__":
    main()
