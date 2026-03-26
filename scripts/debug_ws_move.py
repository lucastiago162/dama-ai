"""
debug_ws_move.py — Captura mensagens WebSocket durante uma partida.

1. Abre o navegador no PlayOK
2. Aguarda uma partida começar
3. Mostra TODAS as mensagens WS em tempo real
4. Faça UMA JOGADA MANUALMENTE e observe as mensagens "sent"
5. Pressione ENTER para encerrar e salvar o log

Uso:
    python scripts/debug_ws_move.py
"""
import asyncio
import json
import time
from playwright.async_api import async_playwright

URL = "https://www.playok.com/pt/damas/"
_messages = []


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        ctx = await browser.new_context()

        # Intercepta WS em TODAS as páginas
        def setup_ws(page):
            def on_ws(ws):
                print(f"\n  [WS] {ws.url[:60]}")
                def on_recv(frame):
                    payload = getattr(frame, "payload", str(frame))
                    msg = {"t": time.time(), "dir": "recv", "data": str(payload)[:500]}
                    _messages.append(msg)
                    try:
                        j = json.loads(payload)
                        print(f"  ← RECV {json.dumps(j)[:200]}")
                    except Exception:
                        print(f"  ← RECV {str(payload)[:200]}")

                def on_sent(frame):
                    payload = getattr(frame, "payload", str(frame))
                    msg = {"t": time.time(), "dir": "sent", "data": str(payload)[:500]}
                    _messages.append(msg)
                    try:
                        j = json.loads(payload)
                        print(f"  → SENT {json.dumps(j)[:200]}")
                    except Exception:
                        print(f"  → SENT {str(payload)[:200]}")

                ws.on("framereceived", on_recv)
                ws.on("framesent", on_sent)

            page.on("websocket", on_ws)

        ctx.on("page", setup_ws)

        page = await ctx.new_page()
        setup_ws(page)
        await page.goto(URL)

        print("\n" + "="*60)
        print("  Instruções:")
        print("  1. Faça login no PlayOK (se necessário)")
        print("  2. Entre numa partida de damas")
        print("  3. Aguarde o oponente")
        print("  4. Faça UMA JOGADA com o mouse")
        print("  5. Pressione ENTER neste terminal para salvar")
        print("="*60)
        print("\n  (mensagens WS aparecerão abaixo em tempo real)\n")

        # Aguarda ENTER em thread separada
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, input)

        # Salva log
        with open("/tmp/ws_moves.json", "w", encoding="utf-8") as f:
            json.dump(_messages, f, indent=2, ensure_ascii=False)

        # Filtra só os "sent" (mensagens que o cliente enviou = jogadas)
        sent = [m for m in _messages if m["dir"] == "sent"]
        print(f"\n=== {len(sent)} mensagens ENVIADAS (jogadas/ações do jogador) ===")
        for m in sent:
            try:
                j = json.loads(m["data"])
                print(f"  {json.dumps(j)}")
            except Exception:
                print(f"  {m['data']}")

        print(f"\nLog completo: /tmp/ws_moves.json ({len(_messages)} mensagens)")
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
