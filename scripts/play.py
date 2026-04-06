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
    args = parser.parse_args()

    # Carrega configuração base (env / .env)
    from dama.runner.config import Config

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

    config = Config(**overrides)

    logging.basicConfig(
        level=getattr(logging, config.log_level, logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        stream=sys.stdout,
    )

    from dama.runner.game_loop import run

    try:
        asyncio.run(run(config))
    except KeyboardInterrupt:
        print("\nBot interrompido pelo usuário.")


if __name__ == "__main__":
    main()
