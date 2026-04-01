"""
Script de arena — compara dois modelos com dashboard em tempo real.

Uso:
    python -m scripts.arena --challenger checkpoints/model_latest.pt \\
                            --champion   checkpoints/model_iter0005.pt

    # Promover automaticamente se ganhar:
    python -m scripts.arena --challenger checkpoints/model_latest.pt \\
                            --champion   checkpoints/model_iter0005.pt \\
                            --promote

Opções:
    --challenger PATH  caminho do modelo desafiante
    --champion   PATH  caminho do modelo campeão
    --games N          número de partidas (padrão: 20)
    --ms N             ms por lance (padrão: 500)
    --win-rate F       taxa mínima para promoção (padrão: 0.55)
    --promote          copia challenger → champion se promovido
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dama.neural.nn_evaluator import NNEvaluator
from dama.training.arena import Arena, ArenaResult


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Arena: compara dois modelos DamaNet")
    p.add_argument("--challenger", required=True)
    p.add_argument("--champion", default=None)
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--ms", type=int, default=500)
    p.add_argument("--win-rate", type=float, default=0.55)
    p.add_argument("--promote", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--log-level", default="WARNING",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


# ------------------------------------------------------------------
# Dashboard
# ------------------------------------------------------------------

def make_dashboard(challenger_path: Path, champion_path: Path,
                   n_games: int, min_win_rate: float):
    """Retorna callback que atualiza o dashboard após cada partida."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        from rich import box
    except ImportError:
        def simple(data: dict) -> None:
            r: ArenaResult = data["result"]
            jogadas = r.wins_challenger + r.wins_champion + r.draws
            print(f"Partida {data['game']:>2}/{data['total']} "
                  f"({'brancas' if data['side'] == 'brancas' else 'pretas ':>7}) "
                  f"{'✓' if data['outcome'] > 0 or (data['outcome'] < 0 and data['side'] == 'pretas') else '✗'} "
                  f"| Placar: {r.wins_challenger}V/{r.draws}E/{r.wins_champion}D "
                  f"({r.win_rate:.0%})")
        return simple

    console = Console()
    history: list[dict] = []

    def callback(data: dict) -> None:
        history.append(data)
        r: ArenaResult = data["result"]
        console.clear()

        # Cabeçalho
        console.print()
        console.print(Panel.fit(
            f"[bold cyan]DamaNet — Arena[/bold cyan]",
            border_style="cyan",
        ))
        console.print()
        console.print(f"  Challenger : [bold]{challenger_path.name}[/bold]")
        console.print(f"  Champion   : [bold]{champion_path.name}[/bold]")
        console.print(f"  Precisa    : [yellow]{min_win_rate:.0%}[/yellow] de vitórias para promover")
        console.print()

        # Progresso
        done = data["game"]
        total = data["total"]
        bar_w = 40
        filled = int(done / total * bar_w)
        prog = "█" * filled + "░" * (bar_w - filled)
        console.print(f"  Progresso  [cyan]{prog}[/cyan] {done}/{total} partidas")
        console.print()

        # Tabela de partidas
        table = Table(box=box.SIMPLE_HEAVY, show_header=True,
                      header_style="bold magenta", expand=False)
        table.add_column("Partida",   justify="center", width=9,  no_wrap=True)
        table.add_column("Lado",      justify="center", width=9,  no_wrap=True)
        table.add_column("Resultado", justify="center", width=11, no_wrap=True)
        table.add_column("Placar",    justify="center", width=14, no_wrap=True)
        table.add_column("Taxa",      justify="right",  width=7,  no_wrap=True)

        wins = draws = losses = 0
        for h in history:
            o = h["outcome"]
            side = h["side"]
            challenger_won = (o > 0 and side == "brancas") or (o < 0 and side == "pretas")
            draw = (o == 0.0)

            if challenger_won:
                wins += 1
                res_str = "[green]✓ vitória[/green]"
            elif draw:
                draws += 1
                res_str = "[yellow]~ empate[/yellow]"
            else:
                losses += 1
                res_str = "[red]✗ derrota[/red]"

            pts = wins + 0.5 * draws
            taxa = pts / (wins + draws + losses)
            cor_taxa = "green" if taxa >= min_win_rate else "red"

            table.add_row(
                str(h["game"]),
                side,
                res_str,
                f"{wins}V / {draws}E / {losses}D",
                f"[{cor_taxa}]{taxa:.0%}[/{cor_taxa}]",
            )

        console.print(table)

        # Placar final em destaque
        pts = r.wins_challenger + 0.5 * r.draws
        taxa = pts / done
        cor = "green" if taxa >= min_win_rate else "red"
        console.print(
            f"  Taxa atual: [{cor}][bold]{taxa:.0%}[/bold][/{cor}]  "
            f"[dim]({r.wins_challenger}V / {r.draws}E / {r.wins_champion}D)[/dim]"
        )

        # Projeção
        restantes = total - done
        pts_max = pts + restantes  # ganha tudo
        taxa_max = pts_max / total
        if taxa >= min_win_rate:
            console.print(f"  [green]→ Já está promovido se mantiver![/green]")
        elif taxa_max < min_win_rate:
            console.print(f"  [red]→ Matematicamente impossível promover.[/red]")
        else:
            precisa = min_win_rate * total - pts
            console.print(
                f"  [yellow]→ Precisa de mais {precisa:.0f} vitórias nas {restantes} restantes.[/yellow]"
            )

    return callback


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    challenger_path = Path(args.challenger)
    champion_path = Path(args.champion) if args.champion \
        else Path("checkpoints/model_latest.pt")

    if not challenger_path.exists():
        print(f"ERRO: challenger não encontrado: {challenger_path}")
        sys.exit(1)
    if not champion_path.exists():
        print(f"ERRO: champion não encontrado: {champion_path}")
        sys.exit(1)

    print(f"Carregando modelos...")
    challenger = NNEvaluator.from_checkpoint(challenger_path, device=args.device)
    champion   = NNEvaluator.from_checkpoint(champion_path,   device=args.device)

    print(f"Iniciando arena: {args.games} partidas, {args.ms}ms/lance")
    print(f"Jogando a 1ª partida... (dashboard aparece ao terminar)\n")

    arena = Arena(
        n_games=args.games,
        ms_per_move=args.ms,
        min_win_rate=args.win_rate,
    )

    callback = make_dashboard(challenger_path, champion_path,
                              args.games, args.win_rate)

    result = arena.compare(challenger, champion, on_game=callback)

    # Resultado final
    print()
    if result.promoted:
        print(f"RESULTADO: PROMOVIDO ({result.win_rate:.0%})")
        if args.promote:
            shutil.copy2(challenger_path, champion_path)
            print(f"Challenger copiado → {champion_path}")
    else:
        print(f"RESULTADO: mantém campeão ({result.win_rate:.0%} < {args.win_rate:.0%})")


if __name__ == "__main__":
    main()
