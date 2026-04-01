"""
Script de treinamento AlphaZero-style para damas com dashboard.

Uso básico:
    python -m scripts.train

Opções:
    --iterations N    número de iterações (padrão: config padrão)
    --games N         partidas por iteração
    --ms N            ms por lance no self-play
    --workers N       processos paralelos (padrão: todos os cores)
    --device cpu|cuda dispositivo de treino
    --no-resume       ignora checkpoints existentes (começa do zero)
    --checkpoint-dir  diretório para salvar checkpoints (padrão: checkpoints/)

Exemplo de treino rápido para teste:
    python -m scripts.train --iterations 3 --games 4 --ms 200 --workers 1
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dama.training.config import TrainingConfig
from dama.training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Treina o modelo DamaNet com self-play AlphaZero-style"
    )
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--games", type=int, default=None)
    p.add_argument("--ms", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument("--hidden-size", type=int, default=None)
    p.add_argument("--n-blocks", type=int, default=None)
    p.add_argument("--log-level", type=str, default="WARNING",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="Nível de log interno (padrão WARNING para não poluir o dashboard)")
    return p.parse_args()


# ------------------------------------------------------------------
# Dashboard
# ------------------------------------------------------------------

def make_dashboard(cfg: TrainingConfig, device: str):
    """Retorna um callback que atualiza o dashboard a cada iteração."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        from rich import box
    except ImportError:
        # Fallback sem rich
        def simple_callback(data: dict) -> None:
            loss = data["loss"]
            pct = f"{loss*100:.1f}%" if loss is not None else "aguardando..."
            print(
                f"Iter {data['iter']:>3}/{data['total']} | "
                f"erro={pct} | "
                f"buffer={data['buffer']:,} | "
                f"B={data['wins_white']} P={data['wins_black']} E={data['draws']} | "
                f"{data['elapsed']:.0f}s"
            )
        return simple_callback

    console = Console()
    history: list[dict] = []

    def _loss_bar(loss_pct: float, width: int = 35) -> str:
        filled = int(loss_pct / 100 * width)
        bar = "█" * filled + "░" * (width - filled)
        if loss_pct > 40:
            color = "red"
        elif loss_pct > 25:
            color = "yellow"
        else:
            color = "green"
        return f"[{color}]{bar}[/{color}]"

    def callback(data: dict) -> None:
        history.append(data)
        console.clear()

        # Cabeçalho
        console.print()
        console.print(Panel.fit(
            f"[bold cyan]DamaNet — Treinamento[/bold cyan]  "
            f"[dim]workers={cfg.n_workers or 'auto'} | "
            f"device={device} | "
            f"partidas/iter={cfg.n_self_play_games}[/dim]",
            border_style="cyan",
        ))
        console.print()

        # Progresso geral
        total_iters = data["total"]
        done = data["iter"]
        pct_done = done / total_iters * 100
        bar_w = 40
        filled = int(pct_done / 100 * bar_w)
        prog_bar = "█" * filled + "░" * (bar_w - filled)
        console.print(
            f"  Progresso  [cyan]{prog_bar}[/cyan] "
            f"[bold]{done}[/bold]/{total_iters} iterações ({pct_done:.0f}%)"
        )
        console.print(
            f"  Buffer     [green]{data['buffer']:,}[/green] / "
            f"{cfg.buffer_max_size:,} exemplos"
        )
        console.print()

        # Tabela de histórico
        table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold magenta",
                      expand=False)
        table.add_column("Iter",         justify="center", width=6,  no_wrap=True)
        table.add_column("Erro",         justify="right",  width=7,  no_wrap=True)
        table.add_column("Curva de Erro",                  width=37, no_wrap=True)
        table.add_column("Brancas",      justify="center", width=8,  no_wrap=True)
        table.add_column("Pretas",       justify="center", width=7,  no_wrap=True)
        table.add_column("Empates",      justify="center", width=8,  no_wrap=True)
        table.add_column("Tempo",        justify="right",  width=7,  no_wrap=True)

        for h in history:
            loss = h["loss"]
            if loss is None:
                loss_str = "[dim]aguard.[/dim]"
                bar_str  = "[dim]buffer insuficiente[/dim]"
            else:
                pct = loss * 100
                loss_str = f"{pct:.1f}%"
                bar_str  = _loss_bar(pct)

            elapsed = h["elapsed"]
            if elapsed >= 60:
                tempo = f"{int(elapsed//60)}m{int(elapsed%60):02d}s"
            else:
                tempo = f"{elapsed:.0f}s"

            table.add_row(
                str(h["iter"]),
                loss_str,
                bar_str,
                str(h["wins_white"]),
                str(h["wins_black"]),
                str(h["draws"]),
                tempo,
            )

        console.print(table)

        # Última loss em destaque
        losses = [h["loss"] for h in history if h["loss"] is not None]
        if losses:
            last = losses[-1] * 100
            best = min(losses) * 100
            trend = ""
            if len(losses) >= 2:
                diff = losses[-1] - losses[-2]
                trend = f"[green]↓ {abs(diff)*100:.1f}pp[/green]" if diff < 0 else f"[red]↑ {abs(diff)*100:.1f}pp[/red]"
            console.print(
                f"  Erro atual: [bold]{last:.1f}%[/bold]  {trend}  "
                f"[dim]melhor até agora: {best:.1f}%[/dim]"
            )

        console.print()
        console.print(
            f"  [dim]Próximo checkpoint: iter "
            f"{((done // cfg.save_every) + 1) * cfg.save_every}  |  "
            f"Ctrl+C para pausar (retoma automaticamente)[/dim]"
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

    cfg = TrainingConfig()
    if args.iterations is not None:
        cfg.n_iterations = args.iterations
    if args.games is not None:
        cfg.n_self_play_games = args.games
    if args.ms is not None:
        cfg.ms_per_move = args.ms
    if args.workers is not None:
        cfg.n_workers = args.workers
    if args.checkpoint_dir is not None:
        cfg.checkpoint_dir = args.checkpoint_dir
        cfg.buffer_path = str(Path(args.checkpoint_dir) / "replay_buffer.pkl")
    if args.hidden_size is not None:
        cfg.hidden_size = args.hidden_size
    if args.n_blocks is not None:
        cfg.n_blocks = args.n_blocks

    print(f"Iniciando treinamento...")
    print(f"  iterações     : {cfg.n_iterations}")
    print(f"  partidas/iter : {cfg.n_self_play_games}")
    print(f"  ms/lance      : {cfg.ms_per_move}")
    print(f"  workers       : {cfg.n_workers or 'auto'}")
    print(f"  device        : {args.device}")
    print(f"  checkpoint_dir: {cfg.checkpoint_dir}")
    print()
    print("Jogando a 1ª rodada de partidas... (dashboard aparece ao terminar)")
    print()

    trainer = Trainer(
        config=cfg,
        device=args.device,
        resume=not args.no_resume,
    )

    callback = make_dashboard(cfg, args.device)
    trainer.train(on_iteration=callback)


if __name__ == "__main__":
    main()
