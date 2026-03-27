"""
Loop principal do jogo.
"""
from __future__ import annotations

import asyncio
import logging

from playwright._impl._errors import TargetClosedError

from ..adapters import get_adapter
from ..browser.driver import create_browser
from ..engine.position import Position
from ..search.alphabeta import Searcher
from ..search.tt import TranspositionTable
from .config import Config

logger = logging.getLogger(__name__)

_JS_GAME_OVER = """
() => {
    // PlayOK: jogo encerrado tem o botão "início" (butnewgame) visível
    const btn = document.querySelector('button.butnewgame');
    if (btn && btn.offsetParent !== null) return true;
    // Ou elemento de resultado visível
    const selectors = ['.tresult', '.result-wrap', '[class*="gameover"]'];
    for (const sel of selectors) {
        const el = document.querySelector(sel);
        if (el && el.offsetParent !== null) return true;
    }
    return false;
}
"""

_JS_CLICK_START = """
() => {
    // Clica no botão "início" (butnewgame) se visível
    const btn = document.querySelector('button.butnewgame');
    if (btn && btn.offsetParent !== null) {
        btn.click();
        return true;
    }
    // Fallback: qualquer botão com texto "início" ou "iniciar"
    for (const b of document.querySelectorAll('button')) {
        const t = b.textContent.trim().toLowerCase();
        if ((t === 'início' || t === 'iniciar' || t === 'start') && b.offsetParent !== null) {
            b.click();
            return true;
        }
    }
    return false;
}
"""

_JS_HAS_BOARD = """
    () => {
        for (const c of document.querySelectorAll('canvas')) {
            if ((c.className.includes('noth') || c.closest('.bcont'))
                && c.width > 300) return true;
        }
        return false;
    }
"""


async def _page_has_board(page) -> bool:
    try:
        return await page.evaluate(_JS_HAS_BOARD)
    except Exception:
        return False


async def _get_game_page(context, main_url: str):
    """
    PlayOK abre o jogo em uma segunda aba.
    Retorna a página do jogo (a que tiver o canvas do tabuleiro).
    """
    for page in context.pages:
        if await _page_has_board(page):
            return page
    return context.pages[-1]


async def _wait_for_start_button(page, timeout_s: int = 60) -> bool:
    """Aguarda e clica no botão 'início' quando aparecer. Retorna True se clicou."""
    logger.info("Aguardando botão 'início'...")
    for _ in range(timeout_s * 2):  # verifica a cada 0.5s
        try:
            clicked = await page.evaluate(_JS_CLICK_START)
            if clicked:
                logger.info("Botão 'início' clicado — nova partida iniciada.")
                return True
        except Exception:
            pass
        await asyncio.sleep(0.5)
    return False


async def run(config: Config) -> None:
    tt = TranspositionTable(size_mb=config.tt_size_mb)
    searcher = Searcher(tt)

    async with create_browser(headless=config.headless) as main_page:
        logger.info("Navegando para %s", config.url)
        await main_page.goto(config.url, wait_until="networkidle")
        context = main_page.context

        logger.info(
            "Aguardando login e início de partida...\n"
            "  → Faça login no PlayOK\n"
            "  → Clique em 'nova mesa de jogo' ou entre numa partida"
        )

        # Cria adapter e injeta interceptor WS em todas as abas futuras
        adapter = get_adapter(config.url)
        await adapter.setup_context(context)

        # Aguarda até aparecer o canvas do jogo
        game_page = None
        for _ in range(300):   # até 5 minutos
            game_page = await _get_game_page(context, config.url)
            if await _page_has_board(game_page):
                logger.info("Tabuleiro detectado!")
                break
            await asyncio.sleep(1)
        else:
            logger.error("Timeout aguardando tabuleiro.")
            return

        # Tenta clicar em "início" se já estiver esperando
        await game_page.evaluate(_JS_CLICK_START)
        await asyncio.sleep(1)

        side_white = await adapter.get_side(game_page)

        logger.info(
            "Bot iniciado | peças=%s (#%d) | tempo_por_jogada=%dms",
            "brancas/cinzas" if side_white else "vermelhas",
            1 if side_white else 2,
            config.move_time_ms,
        )

        while True:
            try:
                # Verifica se a página ainda está aberta
                if game_page.is_closed():
                    logger.info("Página do jogo foi fechada.")
                    break

                # Verifica se o jogo terminou (botão "início" visível)
                game_over = await game_page.evaluate(_JS_GAME_OVER)
                if game_over:
                    logger.info("Jogo encerrado — aguardando nova partida...")
                    clicked = await _wait_for_start_button(game_page, timeout_s=120)
                    if not clicked:
                        logger.info("Sem nova partida em 2 minutos — encerrando.")
                        break
                    # Aguarda o tabuleiro reaparecer após clicar em "início"
                    await asyncio.sleep(2)
                    side_white = await adapter.get_side(game_page)
                    logger.info(
                        "Nova partida | peças=%s (#%d)",
                        "brancas/cinzas" if side_white else "vermelhas",
                        1 if side_white else 2,
                    )
                    continue

                # Aguarda nossa vez
                await adapter.wait_for_our_turn(game_page)

                if game_page.is_closed():
                    logger.info("Jogo encerrado (página fechada).")
                    break

                # Verifica game over novamente (pode ter acontecido durante a espera)
                game_over = await game_page.evaluate(_JS_GAME_OVER)
                if game_over:
                    continue  # volta ao topo do loop para tratar game over

                # Lê a posição
                pos = await adapter.read_position(game_page)

                # Tabuleiro vazio = jogo encerrado ou posição inválida
                if not pos.white_pieces and not pos.black_pieces:
                    logger.warning("Posição vazia detectada — possível fim de jogo.")
                    continue

                # Força a vez correta
                if side_white != pos.turn_white:
                    pos = Position(
                        pos.white_men, pos.black_men,
                        pos.white_kings, pos.black_kings,
                        turn_white=side_white,
                    )

                logger.info(
                    "Posição: wm=%d bm=%d wk=%d bk=%d",
                    bin(pos.white_men).count('1'),
                    bin(pos.black_men).count('1'),
                    bin(pos.white_kings).count('1'),
                    bin(pos.black_kings).count('1'),
                )

                # Calcula melhor jogada
                move = searcher.search(pos, config.move_time_ms)
                logger.info("Jogando: %s", move)

                # Executa no tabuleiro
                await adapter.execute_move(game_page, move, search_pos=pos)

                # Pequena pausa para o servidor processar
                await asyncio.sleep(0.5)

                # Aguarda a vez do oponente E depois a nossa vez de volta
                await adapter.wait_for_our_turn(game_page, after_move=True)

            except TargetClosedError:
                logger.info("Jogo encerrado (conexão perdida ou aba fechada).")
                break
            except Exception as e:
                logger.error("Erro no loop: %s", e, exc_info=True)
                await asyncio.sleep(1)
