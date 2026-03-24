"""
Adaptador para PlayOK (playok.com/pt/damas/).

PlayOK abre o jogo em uma nova janela popup após clicar em "Jogar".
O tabuleiro é renderizado em canvas HTML5.

Estratégia de leitura do tabuleiro:
  1. Injeta JavaScript que inspeciona variáveis globais de estado do jogo
     (o PlayOK expõe o estado via variáveis JS como gd[], gs, etc.)
  2. Fallback: leitura de pixels do canvas (análise de cores)

Estrutura típica do PlayOK:
  - Canvas principal com id "gc" ou "board"
  - Variáveis JS: gd[] (game data/board array), gs (game state), gt (turn)
  - Peças representadas por inteiros no array de tabuleiro
"""
from __future__ import annotations

import asyncio
import logging
import random
from typing import Any

from .base import BoardAdapter
from .registry import register
from ..engine.position import Move, Position

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Mapeamento de valores PlayOK → peças
# Valores comuns no PlayOK (podem variar):
#   1 = peão branco   2 = dama branca
#   3 = peão preto    4 = dama preta  (ou o inverso dependendo da perspectiva)
# Calibre via modo debug se necessário.
# ---------------------------------------------------------------------------
_PLAYOK_EMPTY       = 0
_PLAYOK_WHITE_MAN   = 1
_PLAYOK_WHITE_KING  = 2
_PLAYOK_BLACK_MAN   = 3
_PLAYOK_BLACK_KING  = 4


@register
class PlayOKAdapter(BoardAdapter):
    url_pattern = r"playok\.com"

    def __init__(self) -> None:
        self._game_page = None   # página da janela do jogo (popup)
        self._side_white: bool = True
        self._board_rect: dict | None = None

    # ------------------------------------------------------------------
    # Interface obrigatória
    # ------------------------------------------------------------------

    async def get_side(self, page) -> bool:
        gp = await self._ensure_game_page(page)
        side = await gp.evaluate(_JS_GET_SIDE)
        self._side_white = bool(side)
        logger.info("Jogando com %s", "brancas" if self._side_white else "pretas")
        return self._side_white

    async def wait_for_our_turn(self, page) -> None:
        gp = await self._ensure_game_page(page)
        logger.debug("Aguardando nossa vez...")
        await gp.wait_for_function(_JS_WAIT_TURN, timeout=120_000)
        logger.debug("Nossa vez!")

    async def read_position(self, page) -> Position:
        gp = await self._ensure_game_page(page)

        # Tenta ler via variáveis JS primeiro (mais rápido e confiável)
        board_data = await gp.evaluate(_JS_READ_BOARD)

        if board_data and isinstance(board_data, list) and len(board_data) >= 32:
            return self._board_array_to_position(board_data)

        # Fallback: leitura de pixels do canvas
        logger.warning("Leitura via JS falhou, usando análise de canvas...")
        return await self._read_from_canvas(gp)

    async def execute_move(self, page, move: Move) -> None:
        gp = await self._ensure_game_page(page)
        rect = await self._get_board_rect(gp)
        if not rect:
            raise RuntimeError("Não foi possível localizar o tabuleiro")

        squares = [move.from_sq] + list(move.path)
        for sq in squares:
            px, py = self._sq_to_canvas_coords(sq, rect)
            jitter_x = random.uniform(-rect["sq_size"] * 0.1, rect["sq_size"] * 0.1)
            jitter_y = random.uniform(-rect["sq_size"] * 0.1, rect["sq_size"] * 0.1)
            await gp.mouse.click(px + jitter_x, py + jitter_y)
            await asyncio.sleep(random.uniform(0.08, 0.2))

        logger.info("Executou jogada: %s", move)

    # ------------------------------------------------------------------
    # Gerenciamento da janela popup do jogo
    # ------------------------------------------------------------------

    async def _ensure_game_page(self, page):
        """Retorna a página do jogo. Se ainda não abriu o popup, espera."""
        if self._game_page is not None:
            try:
                await self._game_page.title()  # verifica se ainda está aberta
                return self._game_page
            except Exception:
                self._game_page = None

        # Aguarda o popup do jogo abrir
        logger.info("Aguardando janela do jogo abrir...")
        context = page.context
        # Espera por uma nova página no contexto
        async with context.expect_page(timeout=60_000) as page_info:
            # Se o popup já estava aberto, isso pode falhar — tenta encontrá-lo
            pass

        try:
            popup = await page_info.value
            await popup.wait_for_load_state("networkidle", timeout=15_000)
            self._game_page = popup
            logger.info("Janela do jogo detectada: %s", popup.url)
            return popup
        except Exception:
            # Busca em todas as páginas abertas
            for p in context.pages:
                if "playok" in p.url and p != page:
                    self._game_page = p
                    return p
            raise RuntimeError(
                "Não foi possível encontrar a janela do jogo. "
                "Abra o jogo manualmente no navegador."
            )

    # ------------------------------------------------------------------
    # Leitura do estado via JavaScript
    # ------------------------------------------------------------------

    def _board_array_to_position(self, board: list[int]) -> Position:
        """Converte array de 32 elementos em Position."""
        wm = bm = wk = bk = 0

        if self._side_white:
            w_man  = _PLAYOK_WHITE_MAN
            w_king = _PLAYOK_WHITE_KING
            b_man  = _PLAYOK_BLACK_MAN
            b_king = _PLAYOK_BLACK_KING
        else:
            # Se jogamos com pretas, o servidor pode inverter as perspectivas
            w_man  = _PLAYOK_WHITE_MAN
            w_king = _PLAYOK_WHITE_KING
            b_man  = _PLAYOK_BLACK_MAN
            b_king = _PLAYOK_BLACK_KING

        for i, val in enumerate(board[:32]):
            bit = 1 << i
            if val == w_man:
                wm |= bit
            elif val == w_king:
                wk |= bit
            elif val == b_man:
                bm |= bit
            elif val == b_king:
                bk |= bit

        return Position(wm, bm, wk, bk, turn_white=self._side_white)

    # ------------------------------------------------------------------
    # Leitura via canvas (fallback)
    # ------------------------------------------------------------------

    async def _read_from_canvas(self, gp) -> Position:
        """Lê o estado do tabuleiro analisando pixels do canvas."""
        rect = await self._get_board_rect(gp)
        if not rect:
            raise RuntimeError("Canvas do tabuleiro não encontrado")

        pixel_data = await gp.evaluate(_JS_READ_CANVAS_PIXELS, rect)
        if not pixel_data:
            raise RuntimeError("Não foi possível ler pixels do canvas")

        return self._pixels_to_position(pixel_data, rect)

    async def _get_board_rect(self, gp) -> dict | None:
        if self._board_rect:
            return self._board_rect
        rect = await gp.evaluate(_JS_GET_BOARD_RECT)
        if rect:
            self._board_rect = rect
        return rect

    def _sq_to_canvas_coords(self, sq: int, rect: dict) -> tuple[float, float]:
        """Converte índice de casa (0-31) em coordenadas absolutas na página."""
        row = sq // 4
        col_idx = sq % 4

        if row % 2 == 0:
            col = col_idx * 2 + 1
        else:
            col = col_idx * 2

        if not self._side_white:
            row = 7 - row
            col = 7 - col

        sq_size = rect["sq_size"]
        px = rect["x"] + (col + 0.5) * sq_size
        py = rect["y"] + (row + 0.5) * sq_size
        return px, py

    def _pixels_to_position(self, pixel_data: list[dict], rect: dict) -> Position:
        """Interpreta amostras de pixel em cada casa do tabuleiro."""
        wm = bm = wk = bk = 0

        for i, sample in enumerate(pixel_data[:32]):
            r, g, b = sample["r"], sample["g"], sample["b"]
            piece = _classify_pixel(r, g, b)
            if piece is None:
                continue
            bit = 1 << i
            if piece == "wm":
                wm |= bit
            elif piece == "wk":
                wk |= bit
            elif piece == "bm":
                bm |= bit
            elif piece == "bk":
                bk |= bit

        return Position(wm, bm, wk, bk, turn_white=self._side_white)


# ---------------------------------------------------------------------------
# Classificação de pixel por cor
# (Calibre os intervalos de cor com o modo debug)
# ---------------------------------------------------------------------------

def _classify_pixel(r: int, g: int, b: int) -> str | None:
    """
    Classifica a cor do pixel como tipo de peça.
    Intervalos de cor aproximados para PlayOK — ajuste com debug_dump().
    """
    brightness = (r + g + b) / 3

    # Peça branca/clara (r,g,b todos altos)
    if r > 180 and g > 180 and b > 180:
        return "wm"   # peão branco (distinção de dama é difícil só por cor)

    # Peça escura/preta (r,g,b todos baixos)
    if r < 80 and g < 80 and b < 80:
        return "bm"

    return None  # casa vazia ou cor não reconhecida


# ---------------------------------------------------------------------------
# JavaScript injetado na página do jogo
# ---------------------------------------------------------------------------

_JS_GET_SIDE = """
() => {
    // PlayOK usa variável global 'gc' (game color) ou 'gme' (my color)
    // 0 ou 1 = brancas, 2 = pretas (varia por versão)
    if (typeof gme !== 'undefined') return gme === 1;
    if (typeof gc !== 'undefined')  return gc === 1;
    if (typeof gpc !== 'undefined') return gpc === 1;
    // Fallback: verifica se tem "w" no elemento de cor do jogador
    const el = document.querySelector('.mycolor, .player-color, #mycolor');
    if (el) return el.textContent.toLowerCase().includes('w') ||
                   el.className.includes('white');
    return true;  // assume brancas se não encontrar
}
"""

_JS_WAIT_TURN = """
() => {
    // PlayOK sinaliza a vez via variável 'gmt' (my turn) ou 'gs' (game state)
    if (typeof gmt !== 'undefined') return gmt === 1 || gmt === true;
    if (typeof gt  !== 'undefined' && typeof gme !== 'undefined') return gt === gme;
    // Fallback: procura indicador visual de "sua vez"
    const el = document.querySelector('.yourturn, .your-turn, #yourturn, [class*="turn"]');
    if (el) return el.style.display !== 'none' && el.offsetParent !== null;
    // Último recurso: verifica se o jogo terminou
    if (document.querySelector('.gameend, .game-end, #gameend')) return true;
    return false;
}
"""

_JS_READ_BOARD = """
() => {
    // Tenta múltiplos nomes de variáveis usados pelo PlayOK
    let bd = null;

    // Variante 1: array global 'gd' com 50 ou 32 elementos
    if (typeof gd !== 'undefined' && Array.isArray(gd)) {
        // PlayOK usa indexação 1-50 em algumas versões (10x5 board?)
        // Para damas brasileiras 8x8 deve ser 32 ou 64 elementos
        bd = gd;
    }
    // Variante 2: objeto de jogo 'game' com propriedade board
    else if (typeof game !== 'undefined' && game.board) {
        bd = game.board;
    }
    // Variante 3: gb[] (game board)
    else if (typeof gb !== 'undefined' && Array.isArray(gb)) {
        bd = gb;
    }

    if (!bd) return null;

    // Filtra apenas casas escuras (32 casas de damas)
    // Se o array tem 64 elementos, extrai apenas as casas escuras
    if (bd.length === 64) {
        const dark = [];
        for (let row = 0; row < 8; row++) {
            for (let col = 0; col < 8; col++) {
                const isDark = (row % 2 === 0) ? (col % 2 === 1) : (col % 2 === 0);
                if (isDark) dark.push(bd[row * 8 + col]);
            }
        }
        return dark;
    }

    return Array.from(bd);
}
"""

_JS_GET_BOARD_RECT = """
() => {
    // Encontra o canvas do tabuleiro
    const candidates = [
        document.getElementById('gc'),
        document.getElementById('board'),
        document.getElementById('gamecanvas'),
        document.querySelector('canvas'),
    ];

    for (const el of candidates) {
        if (!el) continue;
        const rect = el.getBoundingClientRect();
        if (rect.width > 100) {
            return {
                x: rect.left,
                y: rect.top,
                width: rect.width,
                height: rect.height,
                sq_size: rect.width / 8,
                selector: el.id || el.tagName,
            };
        }
    }
    return null;
}
"""

_JS_READ_CANVAS_PIXELS = """
(rect) => {
    const canvas = document.getElementById('gc') ||
                   document.getElementById('board') ||
                   document.querySelector('canvas');
    if (!canvas) return null;

    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    const sqSize = canvas.width / 8;
    const samples = [];

    for (let row = 0; row < 8; row++) {
        for (let col = 0; col < 8; col++) {
            const isDark = (row % 2 === 0) ? (col % 2 === 1) : (col % 2 === 0);
            if (!isDark) continue;

            // Amostra o pixel central da casa
            const px = Math.floor((col + 0.5) * sqSize);
            const py = Math.floor((row + 0.5) * sqSize);
            const data = ctx.getImageData(px, py, 1, 1).data;
            samples.push({ r: data[0], g: data[1], b: data[2], row, col });
        }
    }
    return samples;
}
"""
