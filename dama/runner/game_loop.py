"""
Loop principal do jogo.
"""
from __future__ import annotations

import asyncio
import logging

from playwright._impl._errors import TargetClosedError

from ..adapters import get_adapter
from ..adapters.playok import PositionDriftError
from ..browser.driver import create_browser
from ..engine.position import Position
from ..search.alphabeta import Searcher
from ..search.tablebase import get_tablebase
from ..search.tt import TranspositionTable
from .config import Config

logger = logging.getLogger(__name__)


def _build_searcher(config: Config):
    """Cria o motor de busca conforme a configuração.

    use_nn=True  → MCTSSearcher com NNEvaluator (rede neural)
    use_nn=False → Searcher alfa-beta clássico
    """
    if config.use_nn:
        from pathlib import Path
        from ..neural.nn_evaluator import NNEvaluator
        from ..search.mcts_searcher import MCTSSearcher

        model_path = Path(config.nn_model_path)
        if not model_path.exists():
            logger.warning(
                "Modelo NN não encontrado em %s — usando alfa-beta clássico.",
                model_path,
            )
        else:
            evaluator = NNEvaluator.from_checkpoint(model_path, device=config.nn_device)
            tb = get_tablebase()
            searcher = MCTSSearcher(
                evaluator=evaluator,
                tablebase=tb,
                c_puct=1.5,
                add_noise=False,
                temperature=0.0,
            )
            logger.info("Motor: MCTSSearcher + NNEvaluator (%s)", model_path)
            return searcher

    # Alfa-beta clássico (padrão ou fallback)
    tt = TranspositionTable(size_mb=config.tt_size_mb)
    tb = get_tablebase()
    logger.info("Motor: Searcher alfa-beta clássico")
    return Searcher(tt, tablebase=tb)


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
    searcher = _build_searcher(config)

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

        _empty_pos_count = 0  # retentativas consecutivas de posição vazia
        _drift_count = 0      # resync failures consecutivos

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
                    _empty_pos_count = 0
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

                # Tabuleiro vazio = falha de leitura ou fim de jogo
                if not pos.white_pieces and not pos.black_pieces:
                    _empty_pos_count += 1
                    if _empty_pos_count <= 3:
                        logger.warning(
                            "Posição vazia detectada (%d/3) — forçando resync canvas.",
                            _empty_pos_count,
                        )
                        # Força releitura do canvas na próxima chamada de read_position
                        if hasattr(adapter, "_needs_canvas_resync"):
                            adapter._needs_canvas_resync = True
                        await asyncio.sleep(0.5)
                        continue
                    else:
                        logger.warning("Posição vazia persistente — possível fim de jogo.")
                        _empty_pos_count = 0
                        await asyncio.sleep(1)
                        continue

                _empty_pos_count = 0  # posição válida lida com sucesso
                _drift_count = 0      # resync ok, reseta contador

                # Força a vez correta
                if side_white != pos.turn_white:
                    pos = Position(
                        pos.white_men, pos.black_men,
                        pos.white_kings, pos.black_kings,
                        turn_white=side_white,
                    )

                logger.info(
                    "Posição: wm=%d bm=%d wk=%d bk=%d",
                    pos.white_men.bit_count(),
                    pos.black_men.bit_count(),
                    pos.white_kings.bit_count(),
                    pos.black_kings.bit_count(),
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

            except PositionDriftError as e:
                _drift_count += 1
                logger.warning("Resync feito (%d) — rebuscando posição: %s", _drift_count, e)
                # Sempre força resync completo do canvas antes de rebuscar,
                # garantindo posição limpa independente do número de falhas.
                if hasattr(adapter, "_needs_canvas_resync"):
                    adapter._needs_canvas_resync = True
                if _drift_count >= 3:
                    logger.error(
                        "Resync falhou %d vezes seguidas — aguardando 5s.", _drift_count
                    )
                    _drift_count = 0
                    await asyncio.sleep(5)
                else:
                    await asyncio.sleep(1)
                continue
            except TargetClosedError:
                logger.info("Jogo encerrado (conexão perdida ou aba fechada).")
                break
            except Exception as e:
                logger.error("Erro no loop: %s", e, exc_info=True)
                await asyncio.sleep(1)
