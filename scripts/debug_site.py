"""
Script de debug para inspecionar o DOM/canvas do PlayOK em tempo real.

Uso:
    python scripts/debug_site.py

Abre o navegador, você faz login e entra numa partida.
Pressione ENTER no terminal para capturar o estado atual e imprimir:
  - Screenshot do tabuleiro
  - Variáveis JS do jogo
  - Amostras de pixel de cada casa
  - Informações do DOM

Isso ajuda a calibrar o adaptador PlayOK.
"""
from __future__ import annotations

import asyncio
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def main() -> None:
    from playwright.async_api import async_playwright

    print("Iniciando navegador...")
    print("1. Faça login no PlayOK")
    print("2. Entre em uma partida de damas")
    print("3. Quando estiver no jogo, pressione ENTER neste terminal")
    print()

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=False)
        context = await browser.new_context(viewport={"width": 1280, "height": 800})
        page = await context.new_page()

        await page.goto("https://www.playok.com/pt/damas/")
        print("Navegador aberto em playok.com/pt/damas/")
        print()

        # Aguarda o usuário abrir o jogo
        input("Pressione ENTER quando estiver numa partida de damas...")
        print()

        # Descobre todas as páginas abertas
        pages = context.pages
        print(f"Páginas abertas: {len(pages)}")
        for i, p in enumerate(pages):
            print(f"  [{i}] {p.url}")

        # Usa a última página (provavelmente o popup do jogo)
        game_page = pages[-1]
        print(f"\nUsando: {game_page.url}\n")

        # ---------------------------------------------------------------
        # 1. Tira screenshot
        # ---------------------------------------------------------------
        screenshot_path = "/tmp/playok_debug.png"
        await game_page.screenshot(path=screenshot_path, full_page=False)
        print(f"Screenshot salvo em: {screenshot_path}")

        # ---------------------------------------------------------------
        # 2. Inspeciona variáveis JS
        # ---------------------------------------------------------------
        print("\n=== VARIÁVEIS JAVASCRIPT ===")
        js_vars = await game_page.evaluate("""
            () => {
                const result = {};
                const names = ['gd', 'gb', 'game', 'gs', 'gt', 'gme', 'gmt',
                               'gc', 'gpc', 'board', 'gameState', 'state'];
                for (const name of names) {
                    try {
                        const val = window[name];
                        if (val !== undefined) {
                            if (Array.isArray(val)) {
                                result[name] = { type: 'array', length: val.length, first10: val.slice(0, 10) };
                            } else if (typeof val === 'object' && val !== null) {
                                result[name] = { type: 'object', keys: Object.keys(val).slice(0, 20) };
                            } else {
                                result[name] = { type: typeof val, value: val };
                            }
                        }
                    } catch(e) {}
                }
                return result;
            }
        """)
        print(json.dumps(js_vars, indent=2))

        # ---------------------------------------------------------------
        # 3. Inspeciona canvas
        # ---------------------------------------------------------------
        print("\n=== CANVAS / DOM ===")
        dom_info = await game_page.evaluate("""
            () => {
                const info = {};

                // Todos os canvas
                const canvases = document.querySelectorAll('canvas');
                info.canvases = Array.from(canvases).map(c => ({
                    id: c.id,
                    class: c.className,
                    width: c.width,
                    height: c.height,
                    rect: c.getBoundingClientRect(),
                }));

                // Elementos com "board" ou "game" no id/class
                const boardEls = document.querySelectorAll('[id*="board"],[id*="game"],[class*="board"],[class*="game"]');
                info.boardElements = Array.from(boardEls).slice(0, 10).map(el => ({
                    tag: el.tagName,
                    id: el.id,
                    class: el.className,
                    width: el.offsetWidth,
                    height: el.offsetHeight,
                }));

                return info;
            }
        """)
        print(json.dumps(dom_info, indent=2))

        # ---------------------------------------------------------------
        # 4. Amostras de pixel de cada casa (se tiver canvas)
        # ---------------------------------------------------------------
        print("\n=== AMOSTRAS DE PIXEL POR CASA ===")
        pixel_samples = await game_page.evaluate("""
            () => {
                const canvas = document.querySelector('canvas');
                if (!canvas) return 'NENHUM CANVAS ENCONTRADO';

                const ctx = canvas.getContext('2d');
                if (!ctx) return 'SEM CONTEXTO 2D';

                const sqSize = canvas.width / 8;
                const samples = [];

                for (let row = 0; row < 8; row++) {
                    for (let col = 0; col < 8; col++) {
                        const isDark = (row % 2 === 0) ? (col % 2 === 1) : (col % 2 === 0);
                        if (!isDark) continue;

                        const sq_idx = (row * 4) + (col % 2 === 0 ? col/2 : (col-1)/2);
                        const px = Math.floor((col + 0.5) * sqSize);
                        const py = Math.floor((row + 0.5) * sqSize);
                        try {
                            const data = ctx.getImageData(px, py, 1, 1).data;
                            samples.push({
                                sq: sq_idx + 1,  // 1-based para legibilidade
                                row, col,
                                r: data[0], g: data[1], b: data[2], a: data[3]
                            });
                        } catch(e) {
                            samples.push({ sq: sq_idx + 1, row, col, error: e.toString() });
                        }
                    }
                }
                return samples;
            }
        """)
        if isinstance(pixel_samples, list):
            print(f"{'Casa':>5} | {'Linha':>5} | {'Col':>3} | {'R':>3} | {'G':>3} | {'B':>3} | Cor estimada")
            print("-" * 60)
            for s in pixel_samples:
                if "error" in s:
                    print(f"{s['sq']:>5} | ERRO: {s['error']}")
                    continue
                r, g, b = s["r"], s["g"], s["b"]
                if r > 180 and g > 180 and b > 180:
                    est = "BRANCA?"
                elif r < 80 and g < 80 and b < 80:
                    est = "PRETA?"
                elif r > 150 and g > 100 and b < 80:
                    est = "MARROM (casa)?"
                else:
                    est = "VAZIA/DESCONHECIDA"
                print(f"{s['sq']:>5} | {s['row']:>5} | {s['col']:>3} | {r:>3} | {g:>3} | {b:>3} | {est}")
        else:
            print(pixel_samples)

        print("\n=== FIM DO DEBUG ===")
        print("Analise os resultados acima para calibrar o adaptador PlayOK.")
        print("Screenshot em:", screenshot_path)
        print()
        input("Pressione ENTER para fechar o navegador...")
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
