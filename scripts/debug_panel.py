"""
debug_panel.py — Captura HTML do painel do jogo PlayOK.

1. Abre o navegador
2. Detecta quando a JANELA DO JOGO abre (window.open pelo gstart())
3. Aguarda o canvas aparecer
4. Dumpa HTML do painel, variáveis JS e elementos com ▲

Uso:
    python scripts/debug_panel.py
"""
import asyncio
import json
from playwright.async_api import async_playwright

URL = "https://www.playok.com/pt/damas/"

_JS_DUMP = """
() => {
    const result = {};

    // === Username do cookie ===
    const ks = document.cookie.match(/ksession=[^:]+:([^:;]+)/);
    result.selfname_cookie = ks ? ks[1] : null;

    // === Variáveis JS ===
    const jsVarNames = ['selfname','__playok_selfname','gp','gd','g','myturn','__myturn'];
    result.js_vars = {};
    for (const k of jsVarNames) {
        try {
            const v = window[k];
            if (v !== undefined) result.js_vars[k] = JSON.stringify(v).slice(0,300);
        } catch(e) {}
    }

    // === Todos os elementos com ▲ ===
    const triEls = [];
    document.querySelectorAll('*').forEach(el => {
        if (el.textContent.includes('▲') && el.children.length <= 5
            && !el.tagName.match(/^(SCRIPT|STYLE|HTML|BODY|HEAD)$/)) {
            triEls.push({
                tag: el.tagName, cls: el.className, id: el.id,
                text: el.textContent.trim().slice(0,100),
                html: el.outerHTML.slice(0,400),
            });
        }
    });
    result.triangle_elements = triEls;

    // === Texto dos dois primeiros "rows" de jogadores ===
    // Tenta vários seletores comuns no PlayOK
    const panelSelectors = [
        'table.tbl', '.tright', '.tpl', '.tplext',
        'tr[id]', '[class*="pla"]', '[class*="plr"]',
        'td[id]', '.tsins', '.astat',
    ];
    result.panel_matches = {};
    for (const sel of panelSelectors) {
        const els = document.querySelectorAll(sel);
        if (els.length) {
            result.panel_matches[sel] = Array.from(els).slice(0,5).map(e => ({
                cls: e.className, id: e.id,
                text: e.textContent.trim().slice(0,150),
                html: e.outerHTML.slice(0,500),
            }));
        }
    }

    // === Canvas info ===
    const canvases = [];
    document.querySelectorAll('canvas').forEach(c => {
        canvases.push({ id: c.id, cls: c.className, w: c.width, h: c.height });
    });
    result.canvases = canvases;

    // === HTML do body (primeiro 10k) ===
    result.body_html = document.body.innerHTML.slice(0, 10000);

    return result;
}
"""


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        ctx = await browser.new_context()
        page = await ctx.new_page()
        await page.goto(URL)

        print("\n" + "="*60)
        print("  Entre numa partida de damas e aguarde...")
        print("  O script detecta automaticamente quando o jogo abre.")
        print("="*60)

        # Extrai selfname do cookie logo na página principal
        cookie_selfname = await page.evaluate("""
            () => {
                const m = document.cookie.match(/ksession=[^:]+:([^:;]+)/);
                return m ? m[1] : null;
            }
        """)
        if cookie_selfname:
            print(f"\n  ✓ Usuário detectado via cookie: {cookie_selfname}")
        else:
            print("\n  (usuário não detectado no cookie — faça login primeiro)")

        # Aguarda a janela do jogo aparecer (window.open dispara nova page)
        game_page = None
        print("\n  Aguardando janela do jogo abrir...")

        for attempt in range(180):
            pages = ctx.pages
            for pg in pages:
                try:
                    has_canvas = await pg.evaluate("""
                        () => {
                            for (const c of document.querySelectorAll('canvas')) {
                                if (c.width > 300 && c.height > 300) return true;
                            }
                            return false;
                        }
                    """)
                    if has_canvas and pg != page:
                        game_page = pg
                        break
                except Exception:
                    pass
            if game_page:
                break
            if attempt % 10 == 9:
                print(f"  {attempt+1}s | {len(ctx.pages)} página(s) | aguardando canvas...")
            await asyncio.sleep(1)

        if not game_page:
            print("Timeout! Tente novamente entrando na partida.")
            await browser.close()
            return

        print(f"\n  ✓ Jogo detectado em: {game_page.url}")
        await asyncio.sleep(1)  # aguarda renderização

        # Screenshot
        await game_page.screenshot(path="/tmp/panel_debug.png")
        print("  Screenshot: /tmp/panel_debug.png")

        # Dump
        data = await game_page.evaluate(_JS_DUMP)
        data["selfname_cookie_main"] = cookie_selfname

        # Salva JSON
        with open("/tmp/panel_debug.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        # ====== Output resumido ======
        print(f"\n  selfname (cookie jogo): {data.get('selfname_cookie')}")
        print(f"  selfname (cookie lobby): {cookie_selfname}")
        print(f"\n  JS vars: {data.get('js_vars')}")

        print("\n=== CANVAS ===")
        for c in data.get("canvases", []):
            print(f"  id={c['id']!r} cls={c['cls']!r} {c['w']}x{c['h']}")

        print("\n=== ELEMENTOS COM ▲ ===")
        tris = data.get("triangle_elements", [])
        if not tris:
            print("  (nenhum ▲ encontrado — talvez não seja sua vez)")
        for el in tris:
            print(f"  <{el['tag']} class='{el['cls']}' id='{el['id']}'>")
            print(f"    texto: {el['text']!r}")
            print(f"    html:  {el['html'][:250]}")
            print()

        print("\n=== PAINEL DE JOGADORES ===")
        for sel, matches in data.get("panel_matches", {}).items():
            print(f"\n  [{sel}]")
            for m in matches:
                print(f"    cls={m['cls']!r} id={m['id']!r}")
                print(f"    texto: {m['text']!r}")
                print(f"    html: {m['html'][:350]!r}")

        print("\n\nJSON completo: /tmp/panel_debug.json")
        input("\nPressione ENTER para fechar o navegador...")
        await browser.close()

if __name__ == "__main__":
    asyncio.run(main())
