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
import re

from playwright._impl._errors import TargetClosedError

from .base import BoardAdapter
from .registry import register


from ..engine.bitboard import RAY_NE, RAY_NW, RAY_SE, RAY_SW, WHITE_PROMOTION_MASK, BLACK_PROMOTION_MASK
from ..engine.movegen import generate_moves
from ..engine.position import Move, Position

logger = logging.getLogger(__name__)


class PositionDriftError(RuntimeError):
    """Posição do engine divergiu do servidor — resync feito, game loop deve rebuscar."""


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
        self._player_num: int = 1              # 1 ou 2
        self._board_bbox: dict | None = None   # {x, y, sq_size} em coords de página
        self._current_pos: Position | None = None   # posição rastreada via WS
        self._applied_move_count: int = 0           # quantos movimentos já aplicamos
        self._needs_canvas_resync: bool = False     # força replay completo do WS na próxima leitura

    # ------------------------------------------------------------------
    # Configuração do contexto
    # ------------------------------------------------------------------

    async def setup_context(self, context) -> None:
        """Injeta o interceptor de WebSocket em todas as páginas do contexto."""
        await context.add_init_script(_JS_WS_INTERCEPTOR)
        logger.info("Interceptor WebSocket instalado no contexto.")

    # ------------------------------------------------------------------
    # Interface obrigatória
    # ------------------------------------------------------------------

    async def get_side(self, page) -> bool:
        """
        Detecta se o bot joga com peças brancas ou vermelhas.
        No PlayOK: jogador #1 = branco/cinza, jogador #2 = vermelho.
        A aba mostra qual número é o jogador local via CSS active/highlight.
        """
        side = await page.evaluate(_JS_GET_SIDE)
        self._side_white = bool(side)
        self._player_num = 1 if self._side_white else 2
        self._current_pos = Position.initial()
        self._board_bbox = None   # reseta bbox ao iniciar nova partida
        # Pula movimentos de partidas anteriores que já estão no histórico WS
        try:
            self._applied_move_count = await page.evaluate(
                "() => window._ws_state ? window._ws_state.moveHistory.length : 0"
            )
        except Exception:
            self._applied_move_count = 0
        logger.info(
            "Jogando com peças %s (#%d)",
            "brancas/cinzas" if self._side_white else "vermelhas",
            self._player_num,
        )
        return self._side_white

    async def wait_for_our_turn(self, page, after_move: bool = False) -> None:
        """Aguarda ser nossa vez de jogar.

        Indicador primário: validCodes WS não-vazio (servidor liberou nosso turno).
        Fallback: triângulo CSS no timer do jogador.

        Se after_move=True, garante primeiro que os validCodes estejam limpos
        (confirmando que nossa jogada foi registrada) antes de aguardar o retorno.
        """
        try:
            if after_move:
                # Garante que os validCodes da jogada anterior foram limpos
                # (servidor confirma nossa jogada → limpa códigos)
                for _ in range(20):   # até 2s
                    await asyncio.sleep(0.1)
                    codes_empty = not await page.evaluate(_JS_HAS_VALID_CODES)
                    if codes_empty:
                        break
                logger.debug("Aguardando oponente (#%d)...", 3 - self._player_num)

            # Espera nossa vez: validCodes não-vazio ou triângulo CSS
            logger.debug("Aguardando nossa vez (jogador #%d)...", self._player_num)
            await page.wait_for_function(
                _JS_WAIT_TURN,
                arg=self._player_num,
                timeout=120_000,
            )
        except TargetClosedError:
            raise
        except Exception:
            pass
        logger.debug("Nossa vez!")

    async def read_position(self, page) -> Position:
        """Reconstrói o estado do tabuleiro fazendo replay completo do histórico WS.

        Sempre reconstrói do zero a partir de Position.initial() — elimina todos os
        problemas de rastreamento incremental: ecos, race conditions de multi-jump,
        drift de posição e estado de turno incorreto.
        """
        # Aguarda mensagens WS assentes antes de ler o histórico
        await asyncio.sleep(0.3)

        # Detecta multi-jump em trânsito: se o último entry é uma captura,
        # pode ser um leg parcial ainda chegando pelo WS — aguarda mais.
        try:
            history = await page.evaluate(
                "() => window._ws_state ? window._ws_state.moveHistory : []"
            )
            if history and 'x' in history[-1].get("alg", ""):
                await asyncio.sleep(0.35)  # aguarda leg seguinte chegar
        except Exception:
            pass

        # Replay completo desde Position.initial() — zero race conditions
        await self._resync_from_canvas(page)
        return self._current_pos

    @staticmethod
    def _filter_growing_notation(entries: list) -> list:
        """Remove legs intermediários de multi-jumps com notação crescente do PlayOK.

        O PlayOK ecoa capturas múltiplas leg a leg com notação acumulativa:
          leg1 = "d4xb6"        (peça saiu de d4, pousou em b6)
          leg2 = "d4xb6xd8"    (continuação: d4→b6→d8, path completo)

        Manter os dois causa falha no replay: ao aplicar leg1 a peça sai de d4,
        e leg2 tenta começar de d4 (agora vazio). Solução: se o próximo entry do
        mesmo player tem alg que começa com o alg atual (prefixo), o atual é um
        leg intermediário — descartamos ele e ficamos com o completo.
        """
        result = []
        for i, entry in enumerate(entries):
            alg = entry.get("alg", "")
            next_entry = entries[i + 1] if i + 1 < len(entries) else None
            if (
                next_entry is not None
                and 'x' in alg                                      # só capturas têm notação crescente
                and next_entry.get("alg", "").startswith(alg)
                and len(next_entry.get("alg", "")) > len(alg)
            ):
                # Este é um leg intermediário de captura múltipla.
                # O check 'x' in alg é a salvaguarda contra falsos positivos:
                # - Movimentos simples ("d4-e5") nunca são prefixo de capturas
                # - Após uma captura "AxyB", a casa A fica vazia, então o próximo
                #   jogador não pode iniciar de A — logo se alg_next começa com
                #   "AxyB", é obrigatoriamente continuação do mesmo multi-jump.
                # Não checamos player ID: o PlayOK às vezes ecoa legs do mesmo
                # multi-jump com player IDs diferentes.
                logger.debug("Notação crescente: descartando leg parcial '%s' (player=%s → %s)",
                             alg, entry.get("player"), next_entry.get("player"))
                continue
            result.append(entry)
        return result

    async def _resync_from_canvas(self, page) -> None:
        """Reconstrói a posição fazendo replay completo do histórico WS desde a posição inicial.

        O canvas do PlayOK sempre retorna fundo verde (as peças são renderizadas em outra
        camada ou como elementos DOM), portanto não é possível lê-lo de forma confiável.
        A estratégia correta é: pegar o moveHistory completo do WS e replay todos os
        lances a partir de Position.initial(), garantindo consistência perfeita.
        """
        try:
            history = await page.evaluate(
                "() => window._ws_state ? window._ws_state.moveHistory : []"
            )
        except Exception as exc:
            logger.warning("Resync WS: falha ao ler moveHistory: %s", exc)
            self._needs_canvas_resync = False
            return

        if not history:
            logger.warning("Resync WS: moveHistory vazio — mantendo posição atual")
            self._needs_canvas_resync = False
            return

        # Remove legs intermediários de notação crescente antes do replay
        filtered = self._filter_growing_notation(history)

        # Replay desde o início
        self._current_pos = Position.initial()
        replayed = 0
        for entry in filtered:
            alg = entry.get("alg", "")
            if not alg:
                continue
            try:
                self._apply_alg_move(alg)
                replayed += 1
            except Exception as exc:
                logger.warning("Resync WS: falha ao aplicar '%s' (lance %d): %s", alg, replayed + 1, exc)
                break

        self._applied_move_count = len(history)
        self._needs_canvas_resync = False
        pos = self._current_pos
        total_pieces = (pos.white_men.bit_count() + pos.black_men.bit_count() +
                        pos.white_kings.bit_count() + pos.black_kings.bit_count())
        logger.info(
            "Resync por replay WS (%d/%d lances, %d filtrados): wm=%s bm=%s wk=%s bk=%s [%d peças]",
            replayed, len(history), len(history) - len(filtered),
            [b + 1 for b in range(32) if (1 << b) & pos.white_men],
            [b + 1 for b in range(32) if (1 << b) & pos.black_men],
            [b + 1 for b in range(32) if (1 << b) & pos.white_kings],
            [b + 1 for b in range(32) if (1 << b) & pos.black_kings],
            total_pieces,
        )

        # Imprime tabuleiro ASCII para validação visual no log
        logger.info("Posição atual:\n%s", _pos_to_ascii(self._current_pos))

        # Validação cruzada com estado autoritativo do servidor (code 90) quando disponível
        await self._validate_against_server_board(page)

    async def _validate_against_server_board(self, page) -> None:
        """Compara a posição reconstruída por replay com o estado autoritativo do servidor.

        O interceptor WS captura o array code 90 que contém o estado do tabuleiro enviado
        pelo servidor. Se disponível, valida que a contagem de peças bate com nosso replay.
        Divergências são logadas como WARNING para diagnóstico — não interrompe o jogo.
        """
        if self._current_pos is None:
            return
        try:
            server_board = await page.evaluate(
                "() => window._ws_state ? window._ws_state.serverBoard : null"
            )
            if not server_board or len(server_board) != 32:
                return  # servidor ainda não enviou estado de tabuleiro
            # Conta peças ocupadas no estado do servidor (valor != 0 = casa com peça)
            server_piece_count = sum(1 for v in server_board if v != 0)
            pos = self._current_pos
            our_piece_count = (pos.white_men.bit_count() + pos.black_men.bit_count() +
                               pos.white_kings.bit_count() + pos.black_kings.bit_count())
            if server_piece_count > 0 and abs(server_piece_count - our_piece_count) > 1:
                logger.warning(
                    "VALIDAÇÃO SERVIDOR: contagem diverge — servidor=%d peças, replay=%d peças | "
                    "serverBoard=%s",
                    server_piece_count, our_piece_count, server_board,
                )
            else:
                logger.debug(
                    "Validação servidor OK: %d peças (servidor=%d)",
                    our_piece_count, server_piece_count,
                )
        except Exception as exc:
            logger.debug("Validação servidor: falha ao ler serverBoard: %s", exc)


    async def execute_move(self, page, move: Move, search_pos: Position | None = None) -> None:
        """Executa a jogada via WebSocket (sem mouse)."""
        try:
            await self._execute_move_ws(page, move, search_pos=search_pos)
        except PositionDriftError:
            # Posição divergiu: resync já feito dentro de _execute_move_ws.
            # NÃO aplica o lance (que era inválido), NÃO tenta mouse.
            # O game loop vai capturar esta exceção, ler a posição correta e rebuscar.
            raise
        except Exception as exc:
            logger.warning("WS falhou (%s), tentando mouse...", exc)
            await self._execute_move_mouse(page, move)
        # Aplica o lance imediatamente ao _current_pos (não aguarda eco WS).
        # read_position sempre faz replay completo do histórico WS — o eco
        # chegará antes da próxima leitura graças ao wait_for_our_turn.
        if self._current_pos is not None:
            self._current_pos = self._current_pos.apply_move(move)

    async def _execute_move_ws(self, page, move: Move, search_pos: Position | None = None) -> None:
        """Envia jogada via WebSocket usando os códigos do servidor.

        O PlayOK processa capturas múltiplas leg a leg: cada salto é um
        envio WS separado. O servidor fornece novos validCodes após cada leg.
        """
        # Constrói a sequência de legs: (from_sq, to_sq) por salto
        legs = [(move.from_sq, move.path[0])]
        for i in range(1, len(move.path)):
            legs.append((move.path[i - 1], move.path[i]))

        for leg_idx, (leg_from, leg_to) in enumerate(legs):
            # Leg 0: aguarda até 3000ms — a busca MCTS pode ter demorado e os validCodes
            # do servidor podem ter chegado durante o processamento. Se ainda não chegaram,
            # aguardamos. Legs intermediárias: 2s para novos códigos após cada captura.
            wait_ms = 2000 if leg_idx > 0 else 3000
            valid_codes, table_id = await self._wait_for_valid_codes(page, wait_ms=wait_ms)

            if not valid_codes:
                raise RuntimeError(
                    f"Nenhum código WS disponível para leg {leg_idx + 1}/{len(legs)}"
                )

            # Ordena os movimentos legais pelo critério do servidor para esta leg.
            # Na leg 0 usa search_pos (posição que foi buscada) ou _current_pos como fallback;
            # nas seguintes, apenas os códigos disponíveis (captura forçada normalmente).
            if leg_idx == 0:
                ref_pos = search_pos if search_pos is not None else self._current_pos
                legal_moves = generate_moves(ref_pos)
                if not legal_moves:
                    raise RuntimeError("Sem movimentos legais")

                def code_key(m: Move) -> int:
                    # Usa o PRIMEIRO destino do movimento (path[0]) — é o que o servidor
                    # usa para indexar, pois ele processa leg a leg.
                    return 2 * m.from_sq + 288 * m.path[0]

                sorted_moves = sorted(legal_moves, key=code_key)
                sorted_codes = sorted(valid_codes)

                if len(sorted_codes) != len(sorted_moves):
                    logger.warning(
                        "Divergência: %d códigos WS vs %d movimentos do engine — forçando resync canvas\n"
                        "  pos engine: wm=%s bm=%s wk=%s bk=%s turn=%s\n"
                        "  movimentos engine: %s\n"
                        "  códigos WS: %s",
                        len(sorted_codes), len(sorted_moves),
                        [b+1 for b in range(32) if (1<<b) & ref_pos.white_men],
                        [b+1 for b in range(32) if (1<<b) & ref_pos.black_men],
                        [b+1 for b in range(32) if (1<<b) & ref_pos.white_kings],
                        [b+1 for b in range(32) if (1<<b) & ref_pos.black_kings],
                        "brancas" if ref_pos.turn_white else "pretas",
                        [(m.from_sq+1, m.path[0]+1) for m in sorted_moves],
                        sorted_codes,
                    )
                    await self._resync_from_canvas(page)
                    ref_pos = self._current_pos
                    legal_moves = generate_moves(ref_pos)
                    sorted_moves = sorted(legal_moves, key=code_key)
                    if len(sorted_codes) != len(sorted_moves):
                        # Fallback: se há exatamente 1 código WS, o servidor só aceita
                        # 1 movimento — tentamos casar pelo code_key. Isso ocorre quando
                        # o engine gerou movimentos extras por drift de posição.
                        if len(sorted_codes) == 1:
                            the_code = sorted_codes[0]
                            match = next(
                                (m for m in legal_moves if code_key(m) == the_code),
                                None,
                            )
                            if match is not None:
                                logger.warning(
                                    "Fallback 1-código: usando move %d→%d (code=%d)",
                                    match.from_sq + 1, match.path[0] + 1, the_code,
                                )
                                sorted_moves = [match]
                                sorted_codes = [the_code]
                            else:
                                raise PositionDriftError(
                                    f"Divergência persistente após resync: {len(sorted_codes)} WS vs "
                                    f"{len(legal_moves)} engine — code {the_code} não casou com nenhum movimento"
                                )
                        else:
                            raise PositionDriftError(
                                f"Divergência persistente após resync: {len(sorted_codes)} WS vs "
                                f"{len(sorted_moves)} engine"
                            )

                # Encontra o índice do movimento pelo primeiro destino
                move_idx = next(
                    (i for i, m in enumerate(sorted_moves)
                     if m.from_sq == leg_from and m.path[0] == leg_to),
                    None,
                )
                if move_idx is None:
                    logger.warning(
                        "Lance %d→%d não encontrado — forçando resync e rebuscando",
                        leg_from + 1, leg_to + 1,
                    )
                    await self._resync_from_canvas(page)
                    raise PositionDriftError(
                        f"Lance {leg_from + 1}→{leg_to + 1} não está nos movimentos legais. "
                        f"Disponíveis: {[(m.from_sq+1, m.path[0]+1) for m in sorted_moves]}"
                    )
                if move_idx >= len(sorted_codes):
                    raise RuntimeError("Índice de movimento fora do range de códigos")
                code = sorted_codes[move_idx]
            else:
                # Legs intermediárias: normalmente 1 único código (captura forçada).
                # Se houver múltiplos, encontra pelo par (leg_from, leg_to) via code_key.
                sorted_codes = sorted(valid_codes)
                if len(sorted_codes) == 1:
                    code = sorted_codes[0]
                else:
                    # Tenta casar pelo critério de ordenação
                    sorted_keys = sorted(
                        range(len(sorted_codes)),
                        key=lambda i: 2 * leg_from + 288 * leg_to,
                    )
                    code = sorted_codes[0]  # fallback conservador
                    logger.debug(
                        "Leg %d: %d códigos disponíveis, usando primeiro",
                        leg_idx + 1, len(sorted_codes),
                    )

            time_spent = random.randint(30, 80)
            await page.evaluate(
                """([tableId, playerNum, code, timeSpent]) => {
                    const ws = window._ws_state.ws;
                    if (!ws || ws.readyState !== 1) throw new Error('WS não está aberto');
                    ws.send(JSON.stringify({i: [92, tableId, playerNum, code, timeSpent]}));
                }""",
                [table_id, self._player_num, code, time_spent],
            )

            if len(legs) == 1:
                logger.info("Jogada WS: %s → code=%d (table=%d)", move, code, table_id)
                self._last_sent_code = code
            else:
                logger.info(
                    "Multi-jump leg %d/%d: %d→%d → code=%d (table=%d)",
                    leg_idx + 1, len(legs), leg_from + 1, leg_to + 1, code, table_id,
                )
                if leg_idx == 0:
                    self._last_sent_code = code

    async def _wait_for_valid_codes(
        self, page, wait_ms: int = 0
    ) -> tuple[list[int], int | None]:
        """Lê validCodes e tableId do estado WS, aguardando até wait_ms ms se vazio."""
        if wait_ms > 0:
            deadline = wait_ms / 1000
            interval = 0.15
            elapsed = 0.0
            while elapsed < deadline:
                await asyncio.sleep(interval)
                elapsed += interval
                try:
                    state = await page.evaluate(
                        "() => window._ws_state "
                        "? {tableId: window._ws_state.tableId, "
                        "   validCodes: window._ws_state.validCodes, "
                        "   hasWs: !!window._ws_state.ws} : null"
                    )
                    codes = (state or {}).get("validCodes") or []
                    if codes:
                        return codes, (state or {}).get("tableId")
                except Exception:
                    pass
            return [], None

        try:
            state = await page.evaluate(
                "() => window._ws_state "
                "? {tableId: window._ws_state.tableId, "
                "   validCodes: window._ws_state.validCodes, "
                "   hasWs: !!window._ws_state.ws} : null"
            )
            if not state or not state.get("hasWs"):
                raise RuntimeError("WebSocket não interceptado")
            codes = state.get("validCodes") or []
            table_id = state.get("tableId")
            if not table_id:
                raise RuntimeError("tableId não detectado")
            return codes, table_id
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Erro ao ler estado WS: {exc}") from exc

    async def _execute_move_mouse(self, page, move: Move) -> None:
        """Executa a jogada clicando nas casas (fallback)."""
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

        logger.info("Jogada mouse: %s", move)

    # ------------------------------------------------------------------
    # Rastreamento de posição via notação algébrica (WS)
    # ------------------------------------------------------------------

    def _apply_alg_move(self, alg: str) -> None:
        """Aplica um movimento em notação algébrica PlayOK à posição atual.

        Aplica diretamente nos bitboards sem depender de generate_moves.
        Formato: "c3-d4" (simples) ou "c3xe5" ou "c3xe5xg3" (capturas de dama).
        As casas intermediárias nas capturas são destinos de aterrissagem;
        as peças capturadas são aquelas encontradas nos diagonais entre casas consecutivas.
        """
        if self._current_pos is None:
            self._current_pos = Position.initial()

        is_capture = 'x' in alg
        parts = re.split(r"[-x]", alg.strip())
        sqs = [_alg_to_sq(p.strip()) for p in parts if p.strip()]
        if len(sqs) < 2:
            raise ValueError(f"Algébrico inválido: {alg!r}")

        from_sq = sqs[0]
        to_sq = sqs[-1]
        from_bit = 1 << from_sq
        to_bit = 1 << to_sq

        pos = self._current_pos
        wm, bm, wk, bk = pos.white_men, pos.black_men, pos.white_kings, pos.black_kings

        # Identifica a peça em from_sq; tenta também com turno invertido
        def _locate(wm, bm, wk, bk):
            if from_bit & wm: return 'man', True
            if from_bit & wk: return 'king', True
            if from_bit & bm: return 'man', False
            if from_bit & bk: return 'king', False
            return None, None

        piece_type, side_white = _locate(wm, bm, wk, bk)
        if piece_type is None:
            # Tenta com turno invertido — turn não afeta os bitmaps, mas ajuda diagnóstico
            raise ValueError(
                f"Movimento {alg!r}: sem peça em sq{from_sq}. "
                f"wm={bin(wm)} bm={bin(bm)} wk={bin(wk)} bk={bin(bk)}"
            )

        # Para capturas, encontra as peças capturadas nos diagonais entre casas consecutivas.
        # As casas intermediárias na notação são destinos de aterrissagem da dama (ou do peão),
        # e as peças capturadas estão ENTRE elas no diagonal.
        captured_mask = 0
        if is_capture:
            occupied = (wm | bm | wk | bk) & ~from_bit  # remove a peça que está se movendo
            for i in range(len(sqs) - 1):
                cap = _find_piece_between(occupied, sqs[i], sqs[i + 1])
                if cap:
                    captured_mask |= cap
                    occupied &= ~cap  # remove peça capturada para não contar duas vezes

        # Aplica o movimento nos bitboards
        if side_white:
            if piece_type == 'man':
                wm = (wm & ~from_bit) | to_bit
                if to_bit & WHITE_PROMOTION_MASK:
                    wm &= ~to_bit
                    wk |= to_bit
            else:
                wk = (wk & ~from_bit) | to_bit
            bm &= ~captured_mask
            bk &= ~captured_mask
        else:
            if piece_type == 'man':
                bm = (bm & ~from_bit) | to_bit
                if to_bit & BLACK_PROMOTION_MASK:
                    bm &= ~to_bit
                    bk |= to_bit
            else:
                bk = (bk & ~from_bit) | to_bit
            wm &= ~captured_mask
            wk &= ~captured_mask

        self._current_pos = Position(wm, bm, wk, bk, not side_white)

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
            "Tabuleiro localizado: x=%.0f y=%.0f sq_size=%.1f | "
            "canvas=%dx%d board_px=%d scaleX=%.3f",
            bbox["x"], bbox["y"], bbox["sq_size"],
            bbox["canvas_w"], bbox["canvas_h"],
            bbox.get("board_size", 0), bbox.get("scale_x", 1),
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
# Representação ASCII do tabuleiro para validação visual no log
# ---------------------------------------------------------------------------

def _pos_to_ascii(pos: Position) -> str:
    """Tabuleiro colorido para o log — reproduz visualmente o PlayOK.

    Casas escuras: fundo verde (como o tabuleiro real).
    Casas claras:  sem fundo.
    Peças brancas: círculo branco  ●  (bright white)
    Peças vermelhas: círculo vermelho ●
    Damas: ◉  (círculo duplo)
    """
    G  = "\033[48;5;22m"    # fundo verde escuro (casas jogáveis)
    R  = "\033[0m"           # reset
    WP = "\033[97m"          # branco brilhante  (peças brancas)
    RP = "\033[91m"          # vermelho brilhante (peças vermelhas)

    def cell(sq_bit: int) -> str:
        if   sq_bit & pos.white_men:   return f"{G}{WP} ● {R}"
        elif sq_bit & pos.white_kings: return f"{G}{WP} ◉ {R}"
        elif sq_bit & pos.black_men:   return f"{G}{RP} ● {R}"
        elif sq_bit & pos.black_kings: return f"{G}{RP} ◉ {R}"
        else:                           return f"{G}   {R}"

    turn_arrow = "▶ BRANCAS" if pos.turn_white else "▶ VERMELHAS"
    cols = "   a  b  c  d  e  f  g  h"
    lines = [cols]
    sq = 0
    for row in range(8):
        line = f"{8 - row} "
        for col in range(8):
            dark = (row % 2 == 0 and col % 2 == 1) or (row % 2 == 1 and col % 2 == 0)
            if dark:
                line += cell(1 << sq)
                sq += 1
            else:
                line += "   "
        lines.append(line)
    lines += [cols, f"  {turn_arrow}   {WP}●◉{R}=brancas  {RP}●◉{R}=vermelhas"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers de bitboard para _apply_alg_move
# ---------------------------------------------------------------------------

def _find_piece_between(occupied: int, sq1: int, sq2: int) -> int:
    """Retorna bitmask da primeira peça ocupada no diagonal entre sq1 e sq2 (exclusive).

    Caminha passo a passo do sq1 em direção ao sq2 pela diagonal, verificando
    cada casa intermediária em ordem. Isso garante que a peça MAIS PRÓXIMA de sq1
    seja encontrada primeiro, independente do valor do bit.
    """
    def sq_to_rc(sq: int):
        row = sq // 4
        col_idx = sq % 4
        col = col_idx * 2 + 1 if row % 2 == 0 else col_idx * 2
        return row, col

    r1, c1 = sq_to_rc(sq1)
    r2, c2 = sq_to_rc(sq2)
    dr = 1 if r2 > r1 else -1
    dc = 1 if c2 > c1 else -1
    r, c = r1 + dr, c1 + dc
    while (r, c) != (r2, c2):
        col_idx = (c - 1) // 2 if r % 2 == 0 else c // 2
        if 0 <= r < 8 and 0 <= col_idx < 4:
            sq = r * 4 + col_idx
            bit = 1 << sq
            if bit & occupied:
                return bit
        r += dr
        c += dc
    return 0


# ---------------------------------------------------------------------------
# Conversão de notação algébrica → índice de casa (0-31)
# ---------------------------------------------------------------------------

def _alg_to_sq(sq_str: str) -> int:
    """Converte notação PlayOK em índice 0-31 do engine.

    Suporta dois formatos:
      - Numérico:    "22"   → casa 22 (1-indexed) = sq 21 (0-indexed)
      - Algébrico:   "c3"   → coluna c, linha 3 (referencial PlayOK)

    Referencial algébrico PlayOK:
      coluna a-h (esquerda→direita), linha 1-8 (baixo→cima).
      Brancas (jogador #1) ficam embaixo (linhas 1-3 no início).

    Layout do engine (0-indexed):
      linha 0 (topo):    casas escuras nas cols 1,3,5,7
      linha 7 (baixo):   casas escuras nas cols 0,2,4,6
    """
    sq_str = sq_str.strip()
    # Formato numérico: casa 1-32 (mesmo numbering do engine)
    if sq_str.isdigit():
        house = int(sq_str)
        if not (1 <= house <= 32):
            raise ValueError(f"Casa fora do intervalo: {sq_str!r}")
        return house - 1  # converte para 0-indexed
    # Formato algébrico: "c3"
    col = ord(sq_str[0].lower()) - ord('a')  # 0=a … 7=h
    row = int(sq_str[1:])                    # 1=baixo … 8=cima
    engine_row = 8 - row                     # 0=topo, 7=baixo
    if engine_row % 2 == 0:                  # linha par → casas escuras nas cols ÍMPARES
        col_idx = (col - 1) // 2
    else:                                    # linha ímpar → casas escuras nas cols PARES
        col_idx = col // 2
    return engine_row * 4 + col_idx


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
    // PlayOK: #1 = peças BRANCAS/CINZAS (joga primeiro), #2 = peças VERMELHAS
    // Retorna true se somos #1 (brancas), false se somos #2 (vermelhas)
    //
    // Extrai o username do cookie ksession=hash:username:num
    const ks = document.cookie.match(/ksession=[^:]+:([^:;]+)/);
    const selfname = ks ? ks[1] : null;

    // Estrutura: .tplcont tem dois filhos diretos
    //   children[0] = coluna do #1 (float:left)
    //   children[1] = coluna do #2 (float:right)
    const tplcont = document.querySelector('.tplcont');
    if (tplcont && selfname) {
        const cols = Array.from(tplcont.children);
        for (let i = 0; i < cols.length; i++) {
            if (cols[i].textContent.includes(selfname)) {
                // i=0 → somos #1 → peças brancas → side_white=true
                // i=1 → somos #2 → peças vermelhas → side_white=false
                return i === 0;
            }
        }
    }

    // Fallback: assume #1 (brancas) se não detectou
    return true;
}
"""

_JS_WAIT_TURN = """
(playerNum) => {
    // Verifica se o jogo terminou
    const gameOver = document.querySelector('.tresult, [class*="result"], [class*="gameover"]');
    if (gameOver && gameOver.offsetParent !== null) return true;

    // Indicador primário: servidor enviou validCodes → é nossa vez
    if (window._ws_state &&
        Array.isArray(window._ws_state.validCodes) &&
        window._ws_state.validCodes.length > 0) {
        return true;
    }

    // Fallback CSS: triângulo ativo no timer do jogador
    // .tplext[0] = timer do #1, .tplext[1] = timer do #2
    const timers = document.querySelectorAll('.tplext');
    const myTimer = timers[playerNum - 1];
    if (!myTimer) return false;
    const triangle = myTimer.querySelector('div[style*="border-bottom"]');
    if (!triangle) return false;
    return triangle.style.visibility !== 'hidden';
}
"""

_JS_HAS_VALID_CODES = """
() => {
    if (!window._ws_state) return false;
    return Array.isArray(window._ws_state.validCodes) &&
           window._ws_state.validCodes.length > 0;
}
"""

_JS_WS_INTERCEPTOR = """
(function() {
    if (window._ws_state) return;

    window._ws_state = {
        ws: null,
        tableId: null,
        validCodes: [],
        moveHistory: [],
        lastCode90: null,     // payload completo do último msg 90 (estado autoritativo do servidor)
        serverBoard: null     // array[32] com estado das casas extraído do código 90
    };

    var _OrigWS = window.WebSocket;

    function _onMessage(evt) {
        try {
            var msg = JSON.parse(evt.data);
            var arr = msg.i;
            if (!Array.isArray(arr) || arr.length < 2) return;
            var state = window._ws_state;

            if (arr[0] === 90) {
                state.tableId = arr[1];
                state.lastCode90 = Array.from(arr);  // salva payload completo para diagnóstico

                // Encontra padrão "5, N, code1, code2, ..." dentro do array
                var codes = [];
                for (var j = 3; j < arr.length - 2; j++) {
                    if (arr[j] === 5) {
                        var n = arr[j + 1];
                        if (n > 0 && n < 50 && j + 1 + n < arr.length) {
                            var slice = arr.slice(j + 2, j + 2 + n);
                            if (slice.every(function(c) { return typeof c === 'number' && c > 100; })) {
                                codes = slice;
                                break;
                            }
                        }
                    }
                }
                state.validCodes = codes;

                // Extrai board state: procura sequência de exatamente 32 números (0-15)
                // que represente o estado das casas escuras (encoding desconhecido, guardamos bruto)
                state.serverBoard = null;
                for (var k = 3; k < arr.length - 31; k++) {
                    var seq = arr.slice(k, k + 32);
                    if (seq.every(function(v) { return typeof v === 'number' && v >= 0 && v <= 15; })) {
                        // Candidato a board state: verifica se tem valores variados (não todos iguais)
                        var uniq = seq.filter(function(v, i, a) { return a.indexOf(v) === i; });
                        if (uniq.length >= 2 && uniq.length <= 8) {
                            state.serverBoard = seq;
                            break;
                        }
                    }
                }

            } else if (arr[0] === 92 && msg.s && msg.s.length > 0) {
                state.moveHistory.push({alg: msg.s[0], code: arr[3], player: arr[2]});
                state.validCodes = [];
            }
        } catch(e) {}
    }

    function _PatchedWS(url, protocols) {
        var ws = protocols !== undefined ? new _OrigWS(url, protocols) : new _OrigWS(url);
        ws.addEventListener('message', _onMessage);
        window._ws_state.ws = ws;
        return ws;
    }
    _PatchedWS.prototype = _OrigWS.prototype;
    _PatchedWS.CONNECTING = _OrigWS.CONNECTING;
    _PatchedWS.OPEN = _OrigWS.OPEN;
    _PatchedWS.CLOSING = _OrigWS.CLOSING;
    _PatchedWS.CLOSED = _OrigWS.CLOSED;
    window.WebSocket = _PatchedWS;
})();
"""

_JS_FIND_BOARD_BBOX = """
() => {
    // Encontra o canvas do jogo
    let canvas = null;
    for (const c of document.querySelectorAll('canvas')) {
        if ((c.className.includes('noth') || c.closest('.bcont'))
            && c.width > 300 && c.height > 300) {
            canvas = c; break;
        }
    }
    if (!canvas) {
        let mx = 0;
        for (const c of document.querySelectorAll('canvas'))
            if (c.width * c.height > mx) { mx = c.width * c.height; canvas = c; }
    }
    if (!canvas) return { found: false };

    let ctx;
    try { ctx = canvas.getContext('2d'); }
    catch(e) { return { found: false, error: e.toString() }; }

    const W = canvas.width, H = canvas.height;
    const canvasRect = canvas.getBoundingClientRect();

    // Verde do tabuleiro: ~rgb(87, 170, 106)
    const GR = 87, GG = 170, GB = 106, TOL = 35;
    const isGreen = (r,g,b) =>
        Math.abs(r-GR)<TOL && Math.abs(g-GG)<TOL && Math.abs(b-GB)<TOL;

    // Lê TODOS os pixels de uma vez (uma chamada só — eficiente)
    const img = ctx.getImageData(0, 0, W, H).data;

    let bLeft = W, bRight = -1, bTop = H, bBottom = -1;
    for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
            const i = (y * W + x) * 4;
            if (isGreen(img[i], img[i+1], img[i+2])) {
                if (x < bLeft)   bLeft   = x;
                if (x > bRight)  bRight  = x;
                if (y < bTop)    bTop    = y;
                if (y > bBottom) bBottom = y;
            }
        }
    }

    if (bRight < 0 || bBottom < 0) {
        // Fallback: margem típica ~14% horizontal, ~5% vertical
        bLeft   = Math.round(W * 0.14);
        bRight  = Math.round(W * 0.86);
        bTop    = Math.round(H * 0.05);
        bBottom = Math.round(H * 0.95);
    }

    const boardW  = bRight  - bLeft;
    const boardH  = bBottom - bTop;
    const sqSize  = Math.min(boardW, boardH) / 8;  // pixels lógicos por casa

    // Converte posição lógica → coordenadas CSS de página
    const scrollX = window.scrollX || 0;
    const scrollY = window.scrollY || 0;
    const scaleX  = canvasRect.width  / W;
    const scaleY  = canvasRect.height / H;

    return {
        found:      true,
        x:          canvasRect.left + scrollX + bLeft  * scaleX,
        y:          canvasRect.top  + scrollY + bTop   * scaleY,
        sq_size:    sqSize * scaleX,
        canvas_w:   W,  canvas_h:   H,
        board_left: bLeft, board_top: bTop,
        board_size: Math.min(boardW, boardH),
        scale_x:    scaleX,
    };
}
"""

_JS_READ_PIXELS = """
(bbox) => {
    // Lê 5 amostras de pixel por casa escura (centro + 4 pontos radiais).
    // Tenta TODOS os canvases candidatos e usa o que tem a maior distância total do verde.
    // Isso garante que peças sejam detectadas mesmo quando PlayOK usa dois canvases
    // empilhados: um para o fundo (sempre verde) e outro para as peças.
    const GR=87, GG=170, GB=106;

    function readFromCanvas(canvas) {
        let ctx;
        try { ctx = canvas.getContext('2d'); } catch(e) { return null; }
        if (!ctx) return null;

        const W = canvas.width;
        const H = canvas.height;
        const canvasRect = canvas.getBoundingClientRect();
        if (!canvasRect.width || !canvasRect.height) return null;
        const scaleX = W / canvasRect.width;
        const scaleY = H / canvasRect.height;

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

                const pts = [[cx,cy],[cx+r30,cy],[cx-r30,cy],[cx,cy+r30],[cx,cy-r30]];
                const colors = pts.map(([px,py]) => {
                    const ix = Math.max(0, Math.min(W-1, Math.round(px)));
                    const iy = Math.max(0, Math.min(H-1, Math.round(py)));
                    const d  = ctx.getImageData(ix, iy, 1, 1).data;
                    return [d[0], d[1], d[2]];
                });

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

    // Coleta todos os canvases candidatos (dentro de .bcont ou com class noth, >300px)
    const candidates = [];
    for (const c of document.querySelectorAll('canvas')) {
        if ((c.className.includes('noth') || c.closest('.bcont')) && c.width > 300)
            candidates.push(c);
    }
    if (candidates.length === 0) {
        // Fallback: maior canvas da página
        let mx = 0, best = null;
        for (const c of document.querySelectorAll('canvas'))
            if (c.width * c.height > mx) { mx = c.width*c.height; best = c; }
        if (best) candidates.push(best);
    }
    if (candidates.length === 0) return null;

    // Tenta cada canvas; usa o que tem maior soma de distâncias do verde (mais peças visíveis)
    let bestSamples = null;
    let bestTotalDist = -1;
    for (const c of candidates) {
        const s = readFromCanvas(c);
        if (!s) continue;
        const total = s.reduce((acc, p) => acc + p.dist, 0);
        if (total > bestTotalDist) { bestTotalDist = total; bestSamples = s; }
    }
    return bestSamples;
}
"""
