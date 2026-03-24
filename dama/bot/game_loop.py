"""
Loop principal do jogo.
"""
from __future__ import annotations

import logging

from ..adapters import get_adapter
from ..browser.driver import create_browser
from ..engine.position import Position
from ..search.alphabeta import Searcher
from ..search.tt import TranspositionTable
from .config import Config

logger = logging.getLogger(__name__)


async def run(config: Config) -> None:
    tt = TranspositionTable(size_mb=config.tt_size_mb)
    searcher = Searcher(tt)

    async with create_browser(headless=config.headless) as page:
        logger.info("Navegando para %s", config.url)
        await page.goto(config.url, wait_until="networkidle")

        adapter = get_adapter(config.url)
        side_white = await adapter.get_side(page)

        logger.info(
            "Bot iniciado | lado=%s | tempo_por_jogada=%dms",
            "brancas" if side_white else "pretas",
            config.move_time_ms,
        )

        while True:
            try:
                # Aguarda nossa vez
                await adapter.wait_for_our_turn(page)

                # Verifica se o jogo terminou
                game_over = await page.evaluate("""
                    () => !!document.querySelector('.result-wrap')
                """)
                if game_over:
                    logger.info("Jogo encerrado.")
                    break

                # Lê a posição
                pos = await adapter.read_position(page)

                # Ajusta a vez corretamente
                if side_white != pos.turn_white:
                    from ..engine.position import Position as Pos
                    pos = Pos(
                        pos.white_men, pos.black_men,
                        pos.white_kings, pos.black_kings,
                        turn_white=side_white,
                    )

                logger.debug("Posição lida: wm=%d bm=%d wk=%d bk=%d",
                             pos.white_men, pos.black_men,
                             pos.white_kings, pos.black_kings)

                # Calcula melhor jogada
                move = searcher.search(pos, config.move_time_ms)
                logger.info("Jogando: %s", move)

                # Executa no tabuleiro
                await adapter.execute_move(page, move)

            except Exception as e:
                logger.error("Erro no loop: %s", e, exc_info=True)
                # Pequena pausa antes de tentar novamente
                import asyncio
                await asyncio.sleep(1)
