"""
Adaptador para lidraughts.org

Lidraughts usa chessground adaptado para draughts.
As peças são elementos com classes CSS como "piece white man" ou "piece black king"
e posição via atributo "style" com transform: translate(Xpx, Ypx).

Estrutura do DOM esperada:
  <cg-board>
    <piece class="white man" style="transform: translate(Xpx, Ypx)"></piece>
    ...
  </cg-board>
"""
from __future__ import annotations

import asyncio
import logging
import random

from .base import BoardAdapter
from .registry import register
from ..engine.position import Move, Position

logger = logging.getLogger(__name__)

# Tamanho padrão do tabuleiro em pixels (lidraughts usa 400px ou 560px)
_BOARD_SIZE = 400


@register
class LidraughtsAdapter(BoardAdapter):
    url_pattern = r"lidraughts\.org"

    async def get_side(self, page) -> bool:
        """
        Detecta se o bot joga com brancas ou pretas.
        Em lidraughts, o tabuleiro é rotacionado para o jogador local.
        Verifica a orientação do elemento cg-wrap.
        """
        # Aguarda o tabuleiro carregar
        await page.wait_for_selector("cg-board", timeout=15000)
        orientation = await page.evaluate("""
            () => {
                const wrap = document.querySelector('cg-wrap');
                if (!wrap) return 'white';
                return wrap.classList.contains('orientation-black') ? 'black' : 'white';
            }
        """)
        is_white = (orientation == "white")
        logger.info("Jogando com %s", "brancas" if is_white else "pretas")
        return is_white

    async def wait_for_our_turn(self, page) -> None:
        """
        Aguarda até que seja a vez do bot.
        Detecta pela ausência de overlay "waiting" ou presença de cursor ativo.
        """
        logger.debug("Aguardando a vez do bot...")
        await page.wait_for_function("""
            () => {
                // lidraughts mostra .rclock-top .clock--run quando é a vez do oponente
                // e .rclock-bottom .clock--run quando é a nossa vez
                const myClockRunning = document.querySelector('.rclock-bottom .clock--run');
                const gameEnd = document.querySelector('.result-wrap');
                return !!myClockRunning || !!gameEnd;
            }
        """, timeout=120000)
        logger.debug("Vez do bot!")

    async def read_position(self, page) -> Position:
        """
        Lê as peças do DOM e retorna a posição.
        """
        board_size = await self._get_board_size(page)

        pieces_data = await page.evaluate(f"""
            () => {{
                const pieces = [];
                const board = document.querySelector('cg-board');
                if (!board) return pieces;

                const rect = board.getBoundingClientRect();
                const size = rect.width || {board_size};
                const sq_size = size / 8;

                board.querySelectorAll('piece').forEach(el => {{
                    const classes = el.className.split(' ');
                    const color = classes.includes('white') ? 'white' : 'black';
                    const kind  = classes.includes('king') ? 'king' : 'man';
                    const style = el.getAttribute('style') || '';
                    const m = style.match(/translate\\(([-\\d.]+)px,\\s*([-\\d.]+)px\\)/);
                    if (m) {{
                        const x = parseFloat(m[1]);
                        const y = parseFloat(m[2]);
                        const col = Math.round(x / sq_size);
                        const row = Math.round(y / sq_size);
                        pieces.push({{color, kind, row, col}});
                    }}
                }});
                return pieces;
            }}
        """)

        orientation_white = await self.get_side(page)
        return self._pieces_to_position(pieces_data, orientation_white)

    async def execute_move(self, page, move: Move) -> None:
        """
        Executa a jogada clicando nas casas do tabuleiro.
        """
        board_size = await self._get_board_size(page)
        sq_size = board_size / 8
        orientation_white = await self.get_side(page)

        squares = [move.from_sq] + list(move.path)
        for sq in squares:
            px, py = self._sq_to_pixels(sq, sq_size, orientation_white)
            # Adiciona pequena variação para parecer mais humano
            jitter_x = random.uniform(-sq_size * 0.1, sq_size * 0.1)
            jitter_y = random.uniform(-sq_size * 0.1, sq_size * 0.1)

            board = page.locator("cg-board")
            await board.click(
                position={"x": px + jitter_x, "y": py + jitter_y},
                timeout=5000,
            )
            await asyncio.sleep(random.uniform(0.05, 0.15))

        logger.info("Jogada executada: %s", move)

    # ------------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------------

    async def _get_board_size(self, page) -> float:
        size = await page.evaluate("""
            () => {
                const board = document.querySelector('cg-board');
                return board ? board.getBoundingClientRect().width : 400;
            }
        """)
        return float(size) if size else _BOARD_SIZE

    def _sq_to_pixels(
        self, sq: int, sq_size: float, orientation_white: bool
    ) -> tuple[float, float]:
        """Converte índice de casa (0-31) em coordenadas pixel dentro do tabuleiro."""
        row = sq // 4
        col_idx = sq % 4

        if row % 2 == 0:  # linha par: casas escuras nas colunas ímpares
            col = col_idx * 2 + 1
        else:              # linha ímpar: casas escuras nas colunas pares
            col = col_idx * 2

        if not orientation_white:
            # Tabuleiro invertido
            row = 7 - row
            col = 7 - col

        px = (col + 0.5) * sq_size
        py = (row + 0.5) * sq_size
        return px, py

    def _pieces_to_position(
        self, pieces: list[dict], orientation_white: bool
    ) -> Position:
        """Converte lista de peças do DOM em Position."""
        wm = bm = wk = bk = 0

        for p in pieces:
            row = p["row"]
            col = p["col"]

            if not orientation_white:
                row = 7 - row
                col = 7 - col

            sq = self._rc_to_sq(row, col)
            if sq is None:
                logger.warning("Casa inválida: (%d, %d)", row, col)
                continue

            bit = 1 << sq
            if p["color"] == "white":
                if p["kind"] == "king":
                    wk |= bit
                else:
                    wm |= bit
            else:
                if p["kind"] == "king":
                    bk |= bit
                else:
                    bm |= bit

        # Determina de quem é a vez lendo o relógio ativo
        # (simplificado: assumimos que o chamador já sabe pelo wait_for_our_turn)
        return Position(wm, bm, wk, bk, turn_white=True)

    @staticmethod
    def _rc_to_sq(row: int, col: int) -> int | None:
        if row < 0 or row > 7 or col < 0 or col > 7:
            return None
        if row % 2 == 0 and col % 2 == 0:
            return None
        if row % 2 == 1 and col % 2 == 1:
            return None
        return row * 4 + col // 2
