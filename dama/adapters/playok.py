"""
Adaptador para PlayOK (playok.com/pt/damas/).

Estrutura descoberta via engenharia reversa:
  - O jogo roda na mesma aba (não popup)
  - Canvas: class="noth", ~754x600px, dentro de div class="bcont noth usno"
  - O tabuleiro é desenhado no canvas com margem bege ao redor
  - Casas escuras vazias: rgb(87,170,106) — verde
  - Casas claras: rgb(242,242,225) — bege/creme
  - Peças vermelhas (jogador 1): cor central vermelho
  - Peças brancas/cinzas (jogador 2): cor central cinza claro
  - Vez do jogador: triângulo ▲ junto ao timer ativo
  - WebSocket: wss://x.playok.com:17003/ws/
  - Protocolo WS: {"i":[cmd_id,...], "s":[...strings]}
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
# Cores calibradas (RGB) para o PlayOK
# ---------------------------------------------------------------------------
# Casa escura vazia (verde do tabuleiro)
_GREEN_R, _GREEN_G, _GREEN_B = 87, 170, 106
_GREEN_TOL = 30          # tolerância ± para match

# Limiar de brilho para distinguir peça branca de peça vermelha
# Peça branca/cinza: alto brilho em R, G e B (todos > 150)
# Peça vermelha: alto R, baixo G e B (R > 150, G < 100)
# Casa bege (não deveria aparecer nas casas escuras, mas pode ocorrer):
#   R~242, G~242, B~225 (todos altos e próximos)
_PIECE_MIN_BRIGHTNESS = 80   # abaixo disso = sombra/borda, ignora


# ---------------------------------------------------------------------------
# Registra o adaptador
# ---------------------------------------------------------------------------
@register
class PlayOKAdapter(BoardAdapter):
    url_pattern = r"playok\.com"

    def __init__(self) -> None:
        self._side_white: bool | None = None
        self._board_bbox: dict | None = None   # {x, y, sq_size} em coords de página

    # ------------------------------------------------------------------
    # Interface obrigatória
    # ------------------------------------------------------------------

    async def get_side(self, page) -> bool:
        """
        Detecta se o bot joga com peças vermelhas ou brancas.
        No PlayOK: jogador #1 = vermelho, jogador #2 = branco/cinza.
        A aba mostra qual número é o jogador local via CSS active/highlight.
        """
        side = await page.evaluate(_JS_GET_SIDE)
        self._side_white = bool(side)
        logger.info("Jogando com peças %s", "brancas/cinzas (#2)" if self._side_white else "vermelhas (#1)")
        return self._side_white

    async def wait_for_our_turn(self, page) -> None:
        """Aguarda o triângulo ▲ aparecer no nosso timer."""
        logger.debug("Aguardando nossa vez...")
        try:
            await page.wait_for_function(_JS_WAIT_TURN, timeout=120_000)
        except Exception:
            # Verifica se o jogo terminou
            pass
        logger.debug("Nossa vez!")

    async def read_position(self, page) -> Position:
        """Lê o estado do tabuleiro via pixels do canvas."""
        bbox = await self._get_board_bbox(page)
        pixels = await page.evaluate(_JS_READ_PIXELS, bbox)

        if not pixels or not isinstance(pixels, list):
            raise RuntimeError("Não foi possível ler pixels do canvas do PlayOK")

        return self._pixels_to_position(pixels)

    async def execute_move(self, page, move: Move) -> None:
        """Executa a jogada clicando nas casas."""
        bbox = await self._get_board_bbox(page)
        squares = [move.from_sq] + list(move.path)

        for sq in squares:
            px, py = self._sq_to_page_coords(sq, bbox)
            jitter = bbox["sq_size"] * 0.08
            await page.mouse.click(
                px + random.uniform(-jitter, jitter),
                py + random.uniform(-jitter, jitter),
            )
            await asyncio.sleep(random.uniform(0.1, 0.25))

        logger.info("Jogada executada: %s", move)

    # ------------------------------------------------------------------
    # Localização do tabuleiro no canvas
    # ------------------------------------------------------------------

    async def _get_board_bbox(self, page) -> dict:
        """
        Retorna {x, y, sq_size} em coordenadas absolutas de página.
        Determina o offset do tabuleiro dentro do canvas escaneando pixels verdes.
        """
        if self._board_bbox:
            return self._board_bbox

        bbox = await page.evaluate(_JS_FIND_BOARD_BBOX)
        if not bbox or not bbox.get("found"):
            raise RuntimeError(
                "Tabuleiro não encontrado no canvas. "
                "Verifique se está em uma partida ativa."
            )
        self._board_bbox = bbox
        logger.info(
            "Tabuleiro localizado: x=%.0f y=%.0f sq_size=%.0f",
            bbox["x"], bbox["y"], bbox["sq_size"],
        )
        return bbox

    def _sq_to_page_coords(self, sq: int, bbox: dict) -> tuple[float, float]:
        """
        Converte índice de casa (0-31) em coordenadas absolutas de página.
        Considera a orientação do tabuleiro (se jogamos com brancas, está invertido).
        """
        row = sq // 4
        col_idx = sq % 4

        if row % 2 == 0:   # linha par: casas escuras nas colunas ímpares
            col = col_idx * 2 + 1
        else:              # linha ímpar: casas escuras nas colunas pares
            col = col_idx * 2

        # PlayOK: peças vermelhas (side=False = #1) ficam embaixo
        # Se somos brancos (#2), o tabuleiro pode estar invertido
        if self._side_white:
            row = 7 - row
            col = 7 - col

        sq_size = bbox["sq_size"]
        px = bbox["x"] + (col + 0.5) * sq_size
        py = bbox["y"] + (row + 0.5) * sq_size
        return px, py

    # ------------------------------------------------------------------
    # Classificação de pixels
    # ------------------------------------------------------------------

    def _pixels_to_position(self, pixels: list[dict]) -> Position:
        """Converte amostras de pixel em Position."""
        wm = bm = wk = bk = 0

        for s in pixels:
            sq = s["sq"]       # 0-based
            r, g, b = s["r"], s["g"], s["b"]
            piece = _classify_piece(r, g, b)
            if piece is None:
                continue
            bit = 1 << sq

            # "Vermelho" = peças do jogador #1 (red)
            # "Branco"   = peças do jogador #2 (white/gray)
            # O mapeamento para branco/preto do engine depende de quem somos
            if self._side_white:
                # Somos jogador #2 (branco/cinza): branco=nós, vermelho=oponente
                if piece == "white":
                    if "k" in s.get("flags", ""):
                        wk |= bit
                    else:
                        wm |= bit
                elif piece == "red":
                    if "k" in s.get("flags", ""):
                        bk |= bit
                    else:
                        bm |= bit
            else:
                # Somos jogador #1 (vermelho): vermelho=nós, branco=oponente
                if piece == "red":
                    if "k" in s.get("flags", ""):
                        wk |= bit
                    else:
                        wm |= bit
                elif piece == "white":
                    if "k" in s.get("flags", ""):
                        bk |= bit
                    else:
                        bm |= bit

        turn = self._side_white if self._side_white is not None else True
        return Position(wm, bm, wk, bk, turn_white=turn)


# ---------------------------------------------------------------------------
# Classificação de peça por cor RGB
# ---------------------------------------------------------------------------

def _classify_piece(r: int, g: int, b: int) -> str | None:
    """
    Classifica o pixel central de uma casa escura.

    Retorna:
      "white"  — peça branca/cinza (jogador #2)
      "red"    — peça vermelha (jogador #1)
      None     — casa vazia (verde) ou borda/sombra
    """
    # Casa escura vazia: verde PlayOK
    if (
        abs(r - _GREEN_R) < _GREEN_TOL
        and abs(g - _GREEN_G) < _GREEN_TOL
        and abs(b - _GREEN_B) < _GREEN_TOL
    ):
        return None

    # Sombra/borda muito escura — ignora
    if r < _PIECE_MIN_BRIGHTNESS and g < _PIECE_MIN_BRIGHTNESS and b < _PIECE_MIN_BRIGHTNESS:
        return None

    # Peça vermelha: R significativamente maior que G e B
    if r > 120 and r > g * 1.8 and r > b * 1.8:
        return "red"

    # Peça branca/cinza: todos os canais altos e próximos entre si
    if r > 150 and g > 150 and b > 130 and abs(r - g) < 50:
        return "white"

    return None   # indeterminado (borda, reflexo, etc.)


# ---------------------------------------------------------------------------
# JavaScript injetado
# ---------------------------------------------------------------------------

_JS_GET_SIDE = """
() => {
    // PlayOK: jogador #1 tem o indicador ativo (barra colorida na esquerda)
    // #1 = vermelhas, #2 = brancas/cinzas
    // Verifica qual linha de jogador está destacada (background escuro = ativo)
    const rows = document.querySelectorAll('.tplext .astat, .tsinsb .astat, [class*="pln"]');

    // Método alternativo: encontra o elemento com "▲" no timer — esse player é o ativo
    // mas não nos diz quem SOMOS.

    // Tenta pelo número "#1" / "#2" na interface
    // O jogador local geralmente aparece como "#1" ou na posição inferior
    // PlayOK mostra "#1" com fundo vermelho e "#2" com fundo preto nas labels
    const p1label = document.querySelector('.tplext .astat:first-child, .tpl1');
    const p1name  = p1label ? p1label.textContent : '';

    // Verifica se nosso nome está no elemento #1
    // Nosso nome vem do WS/cookie, mas podemos checar via elemento de perfil
    const selfname = window.__playok_selfname || '';

    // Heurística: se selfname está no primeiro player (vermelho), somos #1 (não-branco)
    if (selfname && p1name.includes(selfname)) return false;  // vermelho = não-branco

    // Fallback: assume que somos #1 (vermelho, turn_white=false)
    // O usuário pode corrigir via configuração
    return false;
}
"""

_JS_WAIT_TURN = """
() => {
    // PlayOK mostra "▲" ao lado do timer do jogador que está na vez
    // Precisamos que esse ▲ seja do jogador local (#1 ou #2 dependendo do lado)

    // Busca qualquer indicador de "sua vez" na interface
    // O elemento com ▲ geralmente tem uma classe ativa ou texto específico

    // Método 1: verifica se o elemento de timer do jogador local tem ▲
    const timers = document.querySelectorAll('.astat, [class*="clock"], [class*="timer"]');
    let myTimerActive = false;
    timers.forEach(el => {
        if (el.textContent.includes('▲')) myTimerActive = true;
    });

    // Se meu timer está ativo e o texto tem ▲ = minha vez
    // Na prática, o ▲ aparece SEMPRE no timer do jogador da vez

    // Verifica se o jogo terminou
    const gameOver = document.querySelector('[class*="result"], [class*="gameover"], .tresult');
    if (gameOver && gameOver.offsetParent !== null) return true;

    // Verifica o turno via variável JS (se disponível)
    if (typeof window.__myturn !== 'undefined') return window.__myturn;

    return myTimerActive;
}
"""

_JS_FIND_BOARD_BBOX = """
() => {
    // Encontra o canvas do jogo (não o de anúncio)
    let canvas = null;

    // Canvas do jogo: class="noth", dentro de div.bcont
    for (const c of document.querySelectorAll('canvas')) {
        if (c.className.includes('noth') || c.closest('.bcont')) {
            if (c.width > 300 && c.height > 300) {
                canvas = c;
                break;
            }
        }
    }
    // Fallback: maior canvas da página
    if (!canvas) {
        let maxArea = 0;
        for (const c of document.querySelectorAll('canvas')) {
            const area = c.width * c.height;
            if (area > maxArea) { maxArea = area; canvas = c; }
        }
    }
    if (!canvas) return { found: false };

    const canvasRect = canvas.getBoundingClientRect();
    const W = canvas.width;
    const H = canvas.height;

    // Escaneia pixels para encontrar o tabuleiro verde dentro do canvas
    let ctx;
    try { ctx = canvas.getContext('2d'); } catch(e) { return { found: false, error: e.toString() }; }

    // Verde do tabuleiro: ~rgb(87, 170, 106)
    const GR = 87, GG = 170, GB = 106, TOL = 35;
    const isGreen = (r,g,b) => Math.abs(r-GR)<TOL && Math.abs(g-GG)<TOL && Math.abs(b-GB)<TOL;

    // Escaneia horizontalmente na metade vertical para encontrar início do verde
    let boardLeft = -1, boardRight = -1;
    const midY = Math.floor(H / 2);
    for (let x = 0; x < W; x++) {
        const d = ctx.getImageData(x, midY, 1, 1).data;
        if (isGreen(d[0],d[1],d[2])) { if (boardLeft < 0) boardLeft = x; boardRight = x; }
        else if (boardLeft >= 0 && boardRight > boardLeft + 50) break;
    }

    // Escaneia verticalmente na posição do centro do tabuleiro
    let boardTop = -1, boardBottom = -1;
    if (boardLeft >= 0) {
        const midX = Math.floor((boardLeft + boardRight) / 2);
        for (let y = 0; y < H; y++) {
            const d = ctx.getImageData(midX, y, 1, 1).data;
            if (isGreen(d[0],d[1],d[2])) { if (boardTop < 0) boardTop = y; boardBottom = y; }
            else if (boardTop >= 0 && boardBottom > boardTop + 50) break;
        }
    }

    if (boardLeft < 0 || boardTop < 0) {
        // Fallback: assume posição padrão (margem ~14% nas bordas)
        boardLeft   = Math.round(W * 0.14);
        boardTop    = Math.round(H * 0.05);
        boardRight  = Math.round(W * 0.86);
        boardBottom = Math.round(H * 0.95);
    }

    const boardW  = boardRight - boardLeft;
    const boardH  = boardBottom - boardTop;
    const sqSize  = Math.min(boardW, boardH) / 8;

    // Converte para coordenadas de página (scroll + canvas offset)
    const scrollX = window.scrollX || 0;
    const scrollY = window.scrollY || 0;
    const scaleX  = canvasRect.width  / W;   // CSS scaling
    const scaleY  = canvasRect.height / H;

    return {
        found:   true,
        x:       canvasRect.left + scrollX + boardLeft  * scaleX,
        y:       canvasRect.top  + scrollY + boardTop   * scaleY,
        sq_size: sqSize * scaleX,
        canvas_id: canvas.id,
        canvas_w: W, canvas_h: H,
        board_left: boardLeft, board_top: boardTop,
        board_size: Math.min(boardW, boardH),
    };
}
"""

_JS_READ_PIXELS = """
(bbox) => {
    // Lê 5 amostras de pixel por casa escura (centro + 4 pontos radiais)
    let canvas = null;
    for (const c of document.querySelectorAll('canvas')) {
        if (c.className.includes('noth') || c.closest('.bcont')) {
            if (c.width > 300) { canvas = c; break; }
        }
    }
    if (!canvas) {
        // Fallback: maior canvas
        let mx = 0;
        for (const c of document.querySelectorAll('canvas')) {
            if (c.width * c.height > mx) { mx = c.width*c.height; canvas = c; }
        }
    }
    if (!canvas) return null;

    let ctx;
    try { ctx = canvas.getContext('2d'); } catch(e) { return null; }

    const W = canvas.width;
    const H = canvas.height;
    const scaleX = W / canvas.getBoundingClientRect().width;
    const scaleY = H / canvas.getBoundingClientRect().height;

    // Converte coordenadas de página → canvas
    const canvasRect = canvas.getBoundingClientRect();
    const bLeft  = (bbox.x - canvasRect.left - (window.scrollX||0)) * scaleX;
    const bTop   = (bbox.y - canvasRect.top  - (window.scrollY||0)) * scaleY;
    const sqSize = bbox.sq_size * scaleX;

    const samples = [];
    for (let row = 0; row < 8; row++) {
        for (let col = 0; col < 8; col++) {
            const dark = (row%2===0) ? (col%2===1) : (col%2===0);
            if (!dark) continue;

            const sq = row*4 + Math.floor(col/2);
            const cx = bLeft  + (col + 0.5) * sqSize;
            const cy = bTop   + (row + 0.5) * sqSize;
            const r30 = sqSize * 0.28;

            // 5 amostras: centro + cruz
            const pts = [[cx,cy],[cx+r30,cy],[cx-r30,cy],[cx,cy+r30],[cx,cy-r30]];
            const colors = pts.map(([px,py]) => {
                const ix = Math.max(0,Math.min(W-1,Math.round(px)));
                const iy = Math.max(0,Math.min(H-1,Math.round(py)));
                const d  = ctx.getImageData(ix, iy, 1, 1).data;
                return [d[0],d[1],d[2]];
            });

            // Usa a amostra com maior distância do verde (mais provável ser peça)
            const GR=87,GG=170,GB=106;
            let bestR=colors[0][0], bestG=colors[0][1], bestB=colors[0][2], bestDist=0;
            for (const [r,g,b] of colors) {
                const dist = Math.sqrt((r-GR)**2+(g-GG)**2+(b-GB)**2);
                if (dist > bestDist) { bestDist=dist; bestR=r; bestG=g; bestB=b; }
            }

            samples.push({ sq, row, col, r: bestR, g: bestG, b: bestB, dist: Math.round(bestDist) });
        }
    }
    return samples;
}
"""
