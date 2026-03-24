"""
Script de debug para inspecionar o PlayOK durante uma partida de damas.

Uso:
    python scripts/debug_site.py

IMPORTANTE: Execute DEPOIS de já estar em uma partida ativa no PlayOK
(tabuleiro visível na tela, jogo em andamento).

O script intercepta mensagens WebSocket e captura o estado do DOM quando
o tabuleiro estiver visível (canvas quadrado ≥ 300px).
"""
from __future__ import annotations

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------------------
# Detecção: canvas quadrado grande = tabuleiro de jogo
# ---------------------------------------------------------------------------
_JS_DETECT_BOARD_CANVAS = """
() => {
    for (const c of document.querySelectorAll('canvas')) {
        const r = c.getBoundingClientRect();
        // Tabuleiro real: quadrado, pelo menos 200px, pixels não-pretos
        const isSquare = Math.abs(c.width - c.height) < 20;
        const isLarge  = c.width >= 200;
        if (isSquare && isLarge) {
            // Verifica se tem conteúdo (não tudo preto)
            try {
                const ctx = c.getContext('2d');
                if (ctx) {
                    const d = ctx.getImageData(c.width/2, c.height/2, 1, 1).data;
                    if (d[0] > 10 || d[1] > 10 || d[2] > 10) {
                        return { found: true, id: c.id, w: c.width, h: c.height,
                                 x: r.left, y: r.top };
                    }
                }
            } catch(e) {}
            // Canvas com conteúdo mas CORS bloqueou leitura de pixels
            if (r.width >= 200) return { found: true, id: c.id,
                w: c.width, h: c.height, x: r.left, y: r.top, corsBlocked: true };
        }
    }
    return { found: false };
}
"""

_JS_FULL_CAPTURE = """
(boardInfo) => {
    const result = {
        url: location.href,
        variables: {},
        board: null,
        turn: null,
        myColor: null,
        canvasPixels: null,
        domSnapshot: '',
        allVars: [],
    };

    // ---------------------------------------------------------------
    // 1. Varre TODAS as propriedades do window que possam ser o estado
    // ---------------------------------------------------------------
    const suspicious = [];
    for (const key of Object.keys(window)) {
        if (/^[a-z]/i.test(key) && key.length <= 6) {
            try {
                const v = window[key];
                if (Array.isArray(v) && v.length >= 20 && v.length <= 200) {
                    suspicious.push({
                        name: key, type: 'array', len: v.length,
                        sample: JSON.stringify(v.slice(0, 20))
                    });
                } else if (typeof v === 'number' && v >= 0 && v <= 4) {
                    suspicious.push({ name: key, type: 'number', value: v });
                } else if (typeof v === 'boolean') {
                    suspicious.push({ name: key, type: 'boolean', value: v });
                }
            } catch(e) {}
        }
    }
    result.allVars = suspicious;

    // Variáveis com nomes conhecidos do PlayOK
    const known = ['gd','gb','gt','gme','gmt','gc','gpc','gn','gf','groom',
                   'app','room','state','pos','turn','myturn','mycolor',
                   'dr','g','gi','gid','gsq','gstep','gcnt'];
    for (const n of known) {
        try {
            if (window[n] !== undefined) {
                const v = window[n];
                result.variables[n] = typeof v === 'object'
                    ? JSON.stringify(v).slice(0, 500)
                    : v;
            }
        } catch(e) {}
    }

    // ---------------------------------------------------------------
    // 2. Lê pixels do canvas do tabuleiro
    // ---------------------------------------------------------------
    if (boardInfo && boardInfo.found) {
        const canvas = boardInfo.id
            ? document.getElementById(boardInfo.id)
            : (() => {
                for (const c of document.querySelectorAll('canvas')) {
                    if (c.width === boardInfo.w) return c;
                }
                return null;
              })();

        if (canvas) {
            try {
                const ctx = canvas.getContext('2d');
                const sqSize = canvas.width / 8;
                const samples = [];
                // Amostra o centro de cada casa e também círculos maiores
                for (let row = 0; row < 8; row++) {
                    for (let col = 0; col < 8; col++) {
                        const dark = (row%2===0)?(col%2===1):(col%2===0);
                        if (!dark) continue;
                        const sq = row*4 + Math.floor(col/2);
                        const cx = Math.floor((col + 0.5) * sqSize);
                        const cy = Math.floor((row + 0.5) * sqSize);
                        // 5 amostras: centro + 4 pontos a 30% do raio
                        const r30 = Math.floor(sqSize * 0.3);
                        const pts = [
                            [cx, cy],
                            [cx+r30, cy], [cx-r30, cy],
                            [cx, cy+r30], [cx, cy-r30],
                        ];
                        const colors = pts.map(([px, py]) => {
                            const d = ctx.getImageData(px, py, 1, 1).data;
                            return [d[0], d[1], d[2]];
                        });
                        samples.push({ sq: sq+1, row, col, colors });
                    }
                }
                result.canvasPixels = samples;
            } catch(e) {
                result.canvasPixels = { error: e.toString() };
            }
        }
    }

    // ---------------------------------------------------------------
    // 3. Snapshot do DOM relevante
    // ---------------------------------------------------------------
    const main = document.getElementById('appcont') || document.body;
    result.domSnapshot = main ? main.innerHTML.slice(0, 5000) : '';

    return result;
}
"""

# ---------------------------------------------------------------------------
# Aguardar o tabuleiro aparecer em qualquer página/frame
# ---------------------------------------------------------------------------
async def find_board_page(context, timeout_s=300):
    """
    Retorna (page, frame, board_info) quando o tabuleiro for encontrado
    OU quando o usuário pressionar ENTER.
    """
    print("Aguardando o tabuleiro de damas aparecer no navegador...")
    print("→ Entre em uma partida: clique 'nova mesa de jogo' e aguarde oponente")
    print("→ OU pressione ENTER a qualquer momento para capturar o estado atual")
    print()

    # Monitora ENTER em thread separada
    enter_pressed = asyncio.Event()

    def _wait_enter():
        input()
        enter_pressed.set()

    import threading
    t = threading.Thread(target=_wait_enter, daemon=True)
    t.start()

    for elapsed in range(timeout_s):
        # Verifica ENTER
        if enter_pressed.is_set():
            print("→ ENTER pressionado, capturando agora...")
            break

        for page in context.pages:
            for frame in page.frames:
                try:
                    info = await frame.evaluate(_JS_DETECT_BOARD_CANVAS)
                    if info.get("found"):
                        print(f"✓ Tabuleiro encontrado! canvas {info['w']}x{info['h']} "
                              f"id={info.get('id')!r}")
                        print(f"  Página: {page.url[:70]}")
                        return page, frame, info
                except Exception:
                    pass

        if elapsed % 10 == 9:
            n_pages = len(context.pages)
            print(f"  {elapsed+1}s | {n_pages} página(s) abertas | "
                  f"[ENTER para capturar agora]")
        await asyncio.sleep(1)

    # Captura a página mais recente independente do estado
    best_page = context.pages[-1]
    best_frame = best_page.main_frame
    # Tenta encontrar qualquer canvas
    for page in context.pages:
        for frame in page.frames:
            try:
                info = await frame.evaluate("""
                    () => {
                        const c = document.querySelector('canvas');
                        if (c) {
                            const r = c.getBoundingClientRect();
                            return { found: true, id: c.id, w: c.width, h: c.height,
                                     x: r.left, y: r.top, forced: true };
                        }
                        return { found: false };
                    }
                """)
                if info.get("found") and info.get("w", 0) > 50:
                    best_page, best_frame = page, frame
                    return best_page, best_frame, info
            except Exception:
                pass
    return best_page, best_frame, {"found": False}


# ---------------------------------------------------------------------------
# Interceptação de WebSocket
# ---------------------------------------------------------------------------
_ws_messages: list[dict] = []

def setup_ws_intercept(page):
    """Configura interceptação de mensagens WebSocket."""
    page.on("websocket", lambda ws: _on_ws(ws))

def _on_ws(ws):
    print(f"  [WS] Conectou: {ws.url[:60]}")
    # No Playwright, os handlers de framereceived/framesent recebem
    # um objeto WebSocketFrame com .payload (string ou bytes)
    ws.on("framereceived", lambda f: _ws_messages.append({
        "dir": "recv", "payload": str(getattr(f, "payload", f))[:300]
    }))
    ws.on("framesent", lambda f: _ws_messages.append({
        "dir": "sent", "payload": str(getattr(f, "payload", f))[:300]
    }))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
async def main():
    from playwright.async_api import async_playwright

    print("=" * 60)
    print("  PLAYOK DEBUG v2 — Captura durante partida")
    print("=" * 60)
    print()

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            headless=False,
            args=["--no-sandbox", "--disable-blink-features=AutomationControlled"],
        )
        context = await browser.new_context(
            viewport={"width": 1280, "height": 900},
            user_agent=(
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            ),
        )
        await context.add_init_script(
            "Object.defineProperty(navigator,'webdriver',{get:()=>undefined})"
        )

        page = await context.new_page()
        setup_ws_intercept(page)

        # Intercepta novas páginas também
        context.on("page", lambda p: setup_ws_intercept(p))

        await page.goto("https://www.playok.com/pt/damas/")
        print("Navegador aberto!\n")

        # Aguarda até estar em jogo com tabuleiro visível
        game_page, game_frame, board_info = await find_board_page(context)

        # Pausa para renderização completa
        await asyncio.sleep(2)

        # Screenshot
        ss = "/tmp/playok_board.png"
        await game_page.screenshot(path=ss, full_page=False)
        print(f"\nScreenshot: {ss}")

        # Captura completa
        print("Capturando estado do jogo...")
        data = await game_frame.evaluate(_JS_FULL_CAPTURE, board_info)

        # ---------------------------------------------------------------
        # Imprime resumo
        # ---------------------------------------------------------------
        print("\n" + "=" * 60)
        print("VARIÁVEIS JAVASCRIPT CONHECIDAS:")
        print("=" * 60)
        if data["variables"]:
            for k, v in data["variables"].items():
                print(f"  {k} = {str(v)[:120]}")
        else:
            print("  (nenhuma encontrada)")

        print("\n" + "=" * 60)
        print("VARIÁVEIS SUSPEITAS (arrays curtos, booleans, 0-4):")
        print("=" * 60)
        for v in data["allVars"][:30]:
            print(f"  {v['name']}: {v}")

        print("\n" + "=" * 60)
        print("PIXELS DO CANVAS (5 amostras por casa):")
        print("=" * 60)
        if data["canvasPixels"] and isinstance(data["canvasPixels"], list):
            print(f"{'Casa':>5} | {'r/c':>5} | Centro RGB    | Classificação")
            print("-" * 55)
            for s in data["canvasPixels"]:
                r, g, b = s["colors"][0]  # centro da casa
                avg = (r+g+b)//3
                if r > 180 and g > 180 and b > 180:
                    cls = "BRANCO (peça?)"
                elif r < 60 and g < 60 and b < 60:
                    cls = "PRETO (peça?)"
                elif 60 <= avg <= 180:
                    cls = f"CINZA avg={avg} (casa vazia?)"
                else:
                    cls = f"rgb({r},{g},{b})"
                print(f"{s['sq']:>5} | r{s['row']}c{s['col']} | "
                      f"rgb({r:3d},{g:3d},{b:3d}) | {cls}")
        elif data["canvasPixels"]:
            print("  Erro:", data["canvasPixels"])
        else:
            print("  (canvas não encontrado ou vazio)")

        if _ws_messages:
            print("\n" + "=" * 60)
            print(f"MENSAGENS WEBSOCKET ({len(_ws_messages)} capturadas):")
            print("=" * 60)
            for msg in _ws_messages[:20]:
                print(f"  [{msg['dir']:4s}] {msg['payload'][:100]}")

        # Captura também o HTML completo da página do jogo
        full_html = await game_page.content()
        with open("/tmp/playok_page.html", "w", encoding="utf-8") as f:
            f.write(full_html)
        print(f"HTML completo salvo: /tmp/playok_page.html")

        # Salva relatório
        report = {
            "board_info": board_info,
            "game_data": data,
            "websocket_messages": _ws_messages[:50],
            "page_url": game_page.url,
        }
        with open("/tmp/playok_debug_report.json", "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Relatório completo: /tmp/playok_debug_report.json")

        print("\n" + "=" * 60)
        input("Pressione ENTER para fechar o navegador...")
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
