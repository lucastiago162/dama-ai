"""
Visualizador ao vivo de partidas de self-play.

Mostra 2-3 partidas simultâneas com tabuleiro atualizado a cada lance,
usando o modelo treinado mais recente.

Uso:
    python scripts/assistir.py
    python scripts/assistir.py --games 2 --ms 600
    python scripts/assistir.py --checkpoint checkpoints/model_iter0145.pt
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dama.engine.movegen import generate_moves
from dama.engine.position import Position
from dama.engine.bitboard import popcount
from dama.neural.nn_evaluator import NNEvaluator, VALUE_SCALE
from dama.search.mcts_searcher import MCTSSearcher

try:
    from rich.console import Console
    from rich.live import Live
    from rich.panel import Panel
    from rich.text import Text
    from rich.columns import Columns
    from rich.console import Group
    from rich import box
except ImportError:
    print("Instale rich: pip install rich")
    sys.exit(1)


# ── Mapeamento correto do bitboard ─────────────────────────────────────────
# Layout PDN: 32 casas escuras, índices 0-31
# Linha par  (0,2,4,6): casas escuras nas colunas ÍMPARES (1,3,5,7)
# Linha ímpar(1,3,5,7): casas escuras nas colunas PARES   (0,2,4,6)

def _is_dark(row: int, col: int) -> bool:
    return (row % 2 == 0 and col % 2 == 1) or (row % 2 == 1 and col % 2 == 0)

def _rc_to_sq(row: int, col: int) -> int:
    """(row, col) → índice 0-31 da casa escura."""
    return row * 4 + col // 2


# ── Cores ANSI ─────────────────────────────────────────────────────────────
BG_DARK  = "\033[48;5;22m"    # verde escuro — casas jogáveis
BG_LIGHT = "\033[48;5;237m"   # cinza escuro — casas mortas
BG_LAST  = "\033[48;5;58m"    # verde-amarelado — último lance
FG_WHITE = "\033[97;1m"       # peça branca brilhante
FG_BLACK = "\033[91;1m"       # peça preta (vermelho)
RESET    = "\033[0m"


def board_to_lines(pos: Position, last_sqs: set[int] | None = None) -> list[str]:
    """
    Retorna 10 linhas de texto ANSI representando o tabuleiro 8×8.
    last_sqs: conjunto de índices 0-31 a destacar (último lance).
    """
    if last_sqs is None:
        last_sqs = set()

    header = "   a  b  c  d  e  f  g  h"
    lines = [header]

    for row in range(8):
        rank_label = str(8 - row)
        line = f" {rank_label} "
        for col in range(8):
            if _is_dark(row, col):
                sq  = _rc_to_sq(row, col)
                bit = 1 << sq
                bg  = BG_LAST if sq in last_sqs else BG_DARK

                if   bit & pos.white_men:   cell = f"{bg}{FG_WHITE} ● {RESET}"
                elif bit & pos.white_kings: cell = f"{bg}{FG_WHITE} ◉ {RESET}"
                elif bit & pos.black_men:   cell = f"{bg}{FG_BLACK} ● {RESET}"
                elif bit & pos.black_kings: cell = f"{bg}{FG_BLACK} ◉ {RESET}"
                else:                        cell = f"{bg}   {RESET}"
            else:
                cell = f"{BG_LIGHT}   {RESET}"
            line += cell
        lines.append(line)

    lines.append("   " + "─" * 24)
    return lines


# ── Estado compartilhado por partida ───────────────────────────────────────

@dataclass
class GameState:
    game_id:     int
    pos:         Position      = field(default_factory=Position.initial)
    move_num:    int           = 0
    outcome:     float | None  = None   # None = em andamento
    value_white: float         = 0.0    # estimativa [-1, +1] perspectiva brancas
    last_move:   str           = ""     # "22-18" ou "12x3"
    last_sqs:    set[int]      = field(default_factory=set)
    move_log:    list[str]     = field(default_factory=list)   # últimos lances

    # Placar acumulado
    wins_white:  int = 0
    wins_black:  int = 0
    draws:       int = 0
    games_done:  int = 0

    lock:        threading.Lock = field(default_factory=threading.Lock)


# ── Renderização de um painel ───────────────────────────────────────────────

def render_panel(st: GameState) -> Panel:
    with st.lock:
        pos        = st.pos
        move_num   = st.move_num
        outcome    = st.outcome
        val        = st.value_white
        last_move  = st.last_move
        last_sqs   = set(st.last_sqs)
        move_log   = list(st.move_log[-6:])
        gid        = st.game_id
        ww, bw, dr = st.wins_white, st.wins_black, st.draws
        done       = st.games_done

    board_lines = board_to_lines(pos, last_sqs)
    n_white = popcount(pos.white_pieces)
    n_black = popcount(pos.black_pieces)

    content = Text.from_ansi("\n".join(board_lines))
    content.append("\n")

    # Contagem de peças
    content.append(Text.from_ansi(
        f"  {FG_WHITE}●{RESET} {n_white:2d}  vs  {FG_BLACK}●{RESET} {n_black:2d}"
        f"    Lance {move_num:>3}\n"
    ))

    # Barra de vantagem
    bar_w = 20
    brancas_w = max(0, min(bar_w, int((val + 1) / 2 * bar_w)))
    pretas_w  = bar_w - brancas_w
    bar_ansi  = (
        f"  {FG_WHITE}{'█' * brancas_w}{RESET}"
        f"{FG_BLACK}{'█' * pretas_w}{RESET}"
    )
    content.append(Text.from_ansi(bar_ansi + "\n"))

    # Turno ou resultado
    if outcome is None:
        if pos.turn_white:
            turno = f"  {FG_WHITE}● BRANCAS jogam{RESET}"
        else:
            turno = f"  {FG_BLACK}● PRETAS jogam{RESET}"
        content.append(Text.from_ansi(turno + "\n"))
    else:
        if outcome > 0:
            res = f"  {FG_WHITE}BRANCAS VENCERAM!{RESET}"
        elif outcome < 0:
            res = f"  {FG_BLACK}PRETAS VENCERAM!{RESET}"
        else:
            res = "  EMPATE"
        content.append(Text.from_ansi(res + "\n"))

    # Último lance
    if last_move:
        content.append(Text.from_ansi(f"  Último: [bold]{last_move}[/bold]\n"))

    # Log de lances
    log_str = "  " + "  ".join(move_log) if move_log else ""
    if log_str:
        content.append(f"{log_str}\n", style="dim")

    # Placar
    content.append(
        f"  B:{ww} P:{bw} E:{dr}   partida {done + 1}\n",
        style="dim",
    )

    border = "cyan" if outcome is None else ("white" if (outcome or 0) > 0 else "red")
    return Panel(content, title=f"[bold]Partida {gid}[/bold]",
                 border_style=border, width=34)


# ── Thread de jogo ──────────────────────────────────────────────────────────

def _move_notation(from_sq: int, to_sq: int, captures: int) -> str:
    sep = "x" if captures else "-"
    return f"{from_sq + 1}{sep}{to_sq + 1}"


def play_loop(st: GameState, evaluator: NNEvaluator, ms: int, c_puct: float) -> None:
    """Joga partidas indefinidamente, atualizando st após cada lance."""
    while True:
        pos = Position.initial()

        with st.lock:
            st.pos       = pos
            st.move_num  = 0
            st.outcome   = None
            st.last_move = ""
            st.last_sqs  = set()
            st.move_log  = []
            st.value_white = evaluator.evaluate(pos) / VALUE_SCALE

        move_num = 0

        while True:
            moves = generate_moves(pos)

            if not moves:
                outcome = -1.0 if pos.turn_white else 1.0
                break
            if move_num >= 200:
                outcome = 0.0
                break

            temperature = 1.0 if move_num < 20 else 0.0
            searcher = MCTSSearcher(
                evaluator=evaluator,
                c_puct=c_puct,
                add_noise=(move_num < 20),
                temperature=temperature,
            )

            move     = searcher.search(pos, ms)
            notation = _move_notation(move.from_sq, move.to_sq, move.captures)
            pos      = pos.apply_move(move)
            move_num += 1

            val = evaluator.evaluate(pos) / VALUE_SCALE

            with st.lock:
                st.pos         = pos
                st.move_num    = move_num
                st.value_white = val
                st.last_move   = notation
                st.last_sqs    = {move.from_sq, move.to_sq}
                st.move_log.append(notation)
                if len(st.move_log) > 30:
                    st.move_log = st.move_log[-30:]

        # Partida encerrada
        with st.lock:
            st.outcome = outcome
            st.games_done += 1
            if outcome > 0:   st.wins_white += 1
            elif outcome < 0: st.wins_black += 1
            else:             st.draws      += 1

        time.sleep(2.5)   # pausa para o usuário ver o resultado final


# ── Loop de renderização ────────────────────────────────────────────────────

def render_loop(states: list[GameState], ckpt_name: str, ms: int) -> None:
    console = Console()
    with Live(console=console, refresh_per_second=3, screen=True) as live:
        while True:
            panels = [render_panel(s) for s in states]
            grid   = Columns(panels, equal=True, expand=False)

            total_games = sum(s.games_done for s in states)
            header = Panel.fit(
                f"[bold cyan]DamaNet — Self-play ao vivo[/bold cyan]   "
                f"[dim]{ckpt_name}  |  {ms}ms/lance  |  "
                f"{total_games} partidas concluídas  |  Ctrl+C para sair[/dim]",
                border_style="cyan",
            )

            legend = Text.from_ansi(
                f"  {FG_WHITE}● brancas{RESET}   {FG_BLACK}● pretas{RESET}"
                f"   ◉ = dama   {BG_LAST}   {RESET} = último lance\n"
            )

            live.update(Group(header, legend, grid))
            time.sleep(0.33)


# ── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Visualizador ao vivo de self-play")
    p.add_argument("--games",      type=int,   default=3,   help="Partidas simultâneas (1-4)")
    p.add_argument("--ms",         type=int,   default=400, help="ms por lance")
    p.add_argument("--c-puct",     type=float, default=1.5)
    p.add_argument("--checkpoint", type=str,   default=None, help="Checkpoint específico (padrão: campeão atual)")
    p.add_argument("--checkpoint-dir", type=str, default=None, help="Diretório de checkpoints (padrão: igual ao treino)")
    args = p.parse_args()

    n = max(1, min(4, args.games))

    # Diretório de checkpoints — usa o mesmo padrão do TrainingConfig
    from dama.training.config import TrainingConfig
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else Path(TrainingConfig().checkpoint_dir)

    # Localiza checkpoint — prioridade: campeão > último iter > latest
    ckpt_path: Path | None = None
    ckpt_label_suffix = ""
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        champion = ckpt_dir / "model_champion.pt"
        if champion.exists():
            ckpt_path = champion
            ckpt_label_suffix = " [campeão]"
        else:
            candidates = sorted(ckpt_dir.glob("model_iter*.pt"))
            if candidates:
                ckpt_path = candidates[-1]
            elif (ckpt_dir / "model_latest.pt").exists():
                ckpt_path = ckpt_dir / "model_latest.pt"

    if ckpt_path is None or not ckpt_path.exists():
        print("Nenhum checkpoint encontrado. Treine com: bash treinar.sh")
        sys.exit(1)

    print(f"Carregando {ckpt_path} …")
    evaluator  = NNEvaluator.from_checkpoint(ckpt_path)
    ckpt_label = ckpt_path.name + ckpt_label_suffix

    # Verifica peças na posição inicial
    pos = Position.initial()
    nw = popcount(pos.white_pieces)
    nb = popcount(pos.black_pieces)
    print(f"Posição inicial: {nw} peças brancas, {nb} peças pretas")
    assert nw == 12 and nb == 12, f"ERRO: posição inicial incorreta! ({nw}, {nb})"

    print(f"Iniciando {n} partida(s) simultânea(s) ({args.ms}ms/lance)…")
    time.sleep(0.5)

    states  = [GameState(game_id=i + 1) for i in range(n)]
    threads = [
        threading.Thread(
            target=play_loop,
            args=(s, evaluator, args.ms, args.c_puct),
            daemon=True,
        )
        for s in states
    ]
    for t in threads:
        t.start()

    try:
        render_loop(states, ckpt_label, args.ms)
    except KeyboardInterrupt:
        print("\nSaindo…")


if __name__ == "__main__":
    main()
