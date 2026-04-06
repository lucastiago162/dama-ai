"""
Análise de evolução da IA: torneio entre checkpoints.
Compara iterações consecutivas para medir progresso.

Uso: python scripts/evo_analysis.py
"""
from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
logging.basicConfig(level=logging.WARNING)  # silencia logs internos

from pathlib import Path
from dama.neural.nn_evaluator import NNEvaluator
from dama.training.arena import Arena
from dama.engine.position import Position
from dama.search.mcts_searcher import MCTSSearcher

CHECKPOINTS_DIR = Path("checkpoints")

# Iterações a comparar
MILESTONES = [5, 25, 60, 85, 110, 145]

ARENA_GAMES = 20        # jogos por confronto (10 cada lado)
MS_PER_MOVE = 200       # 200ms por lance — rápido mas não aleatório
MIN_WIN_RATE = 0.55


def ckpt(it: int) -> Path:
    return CHECKPOINTS_DIR / f"model_iter{it:04d}.pt"


def play_match(it_challenger: int, it_champion: int) -> dict:
    challenger = NNEvaluator.from_checkpoint(ckpt(it_challenger))
    champion   = NNEvaluator.from_checkpoint(ckpt(it_champion))
    arena = Arena(
        n_games=ARENA_GAMES,
        ms_per_move=MS_PER_MOVE,
        min_win_rate=MIN_WIN_RATE,
    )
    result = arena.compare(challenger, champion)
    return {
        "challenger": it_challenger,
        "champion":   it_champion,
        "wins_c":     result.wins_challenger,
        "draws":      result.draws,
        "wins_ch":    result.wins_champion,
        "win_rate":   result.win_rate,
        "promoted":   result.promoted,
    }


def estimate_value_confidence(it: int) -> float:
    """Retorna valor médio absoluto predito em posições após o 1º lance.
    Um modelo bem calibrado deve ter valores próximos de 0 (equilíbrio)."""
    from dama.engine.movegen import generate_moves
    evaluator = NNEvaluator.from_checkpoint(ckpt(it))
    pos = Position.initial()
    moves = generate_moves(pos)
    values = []
    for mv in moves[:8]:  # primeiros 8 lances da posição inicial
        child = pos.apply_move(mv)
        val = evaluator.evaluate(child)
        values.append(abs(val) / 1000.0)  # normaliza para [0,1]
    return sum(values) / len(values) if values else 0.0


def bar(win_rate: float, width: int = 20) -> str:
    filled = int(round(win_rate * width))
    return "█" * filled + "░" * (width - filled)


def main() -> None:
    print("\n" + "="*65)
    print("  ANÁLISE DE EVOLUÇÃO — TORNEIO ENTRE CHECKPOINTS")
    print("="*65)
    print(f"  Marcos: {MILESTONES}")
    print(f"  Partidas por confronto: {ARENA_GAMES}  |  {MS_PER_MOVE}ms/lance")
    print("="*65)

    # Verifica checkpoints disponíveis
    available = [it for it in MILESTONES if ckpt(it).exists()]
    missing   = [it for it in MILESTONES if not ckpt(it).exists()]
    if missing:
        print(f"\n  [!] Checkpoints não encontrados: {missing}")
    if len(available) < 2:
        print("  Preciso de pelo menos 2 checkpoints. Abortando.")
        return

    print(f"\n  Checkpoints prontos: iter {available}\n")

    results = []
    for i in range(len(available) - 1):
        old_it = available[i]
        new_it = available[i + 1]
        print(f"  ▶  iter {old_it:3d} vs iter {new_it:3d}  …", end="", flush=True)
        r = play_match(new_it, old_it)   # novo desafia antigo
        results.append(r)
        promoted = "✓ MELHOROU" if r["promoted"] else "  igual/pior"
        print(f"  {r['win_rate']*100:4.0f}%  {promoted}")

    # Tabela final
    print("\n" + "="*65)
    print(f"  {'Confronto':20s}  {'Taxa de vitória':15s}  {'V / E / D':12s}  {'Status':12s}")
    print("-"*65)
    for r in results:
        confronto = f"iter{r['challenger']:3d} vs iter{r['champion']:3d}"
        taxa = f"{r['win_rate']*100:5.1f}%  {bar(r['win_rate'])}"
        ved  = f"{r['wins_c']:2d}/{r['draws']:2d}/{r['wins_ch']:2d}"
        status = "MELHOROU" if r["promoted"] else "estável"
        print(f"  {confronto:20s}  {taxa:22s}  {ved:10s}  {status}")
    print("="*65)

    # Estimativa de calibração de valor
    print("\n  CALIBRAÇÃO DE VALOR (menor = mais equilibrado):")
    print(f"  {'iter':>6s}   {'confiança média':>18s}")
    print("  " + "-"*30)
    for it in available:
        conf = estimate_value_confidence(it)
        print(f"  iter {it:3d}   {conf:6.4f}  {bar(min(conf/0.5, 1.0), 15)}")

    print("\n  Interpretação:")
    print("  • Taxa de vitória > 55%: nova versão é genuinamente melhor")
    print("  • Calibração de valor: próximo de 0 = avaliação equilibrada")
    print("  • Se todas as rodadas mostram melhoria progressiva → treino OK\n")


if __name__ == "__main__":
    main()
