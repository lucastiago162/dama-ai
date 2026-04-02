"""
Avalia um modelo treinado contra o HCE (bot clássico) ou outro modelo.

Uso:
    python scripts/evaluate_model.py --model models/best.pt --games 40
    python scripts/evaluate_model.py --model-a models/v1.pt --model-b models/v2.pt
"""
from __future__ import annotations

import argparse
import logging
import sys

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia modelos de damas")
    parser.add_argument("--model",   default=None, help="Modelo para avaliar contra HCE")
    parser.add_argument("--model-a", default=None, help="Modelo A (para arena A vs B)")
    parser.add_argument("--model-b", default=None, help="Modelo B (para arena A vs B)")
    parser.add_argument("--games",   type=int, default=40, help="Número de jogos")
    parser.add_argument("--sims",    type=int, default=200, help="Simulações MCTS")
    parser.add_argument("--log",     default="INFO", help="Nível de log")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        stream=sys.stdout,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from dama.nn.model import DamaNet
    from dama.training.arena import run_arena

    def load_model(path: str) -> DamaNet:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model_kwargs = checkpoint.get("model_kwargs", {})
        model = DamaNet(**model_kwargs)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model

    if args.model:
        # Modelo vs modelo (self-arena com versão não treinada como baseline)
        model_a = load_model(args.model)
        # Baseline: modelo aleatório (pesos iniciais)
        model_kwargs = {}
        checkpoint = torch.load(args.model, map_location=device, weights_only=False)
        if "model_kwargs" in checkpoint:
            model_kwargs = checkpoint["model_kwargs"]
        model_b = DamaNet(**model_kwargs)  # pesos aleatórios

        print(f"Avaliando {args.model} vs modelo aleatório ({args.games} jogos)...")
        result = run_arena(model_a, model_b, args.games, device, args.sims)

    elif args.model_a and args.model_b:
        model_a = load_model(args.model_a)
        model_b = load_model(args.model_b)

        print(f"Arena: {args.model_a} vs {args.model_b} ({args.games} jogos)...")
        result = run_arena(model_a, model_b, args.games, device, args.sims)

    else:
        parser.error("Especifique --model ou --model-a e --model-b")
        return

    print("\n" + "=" * 50)
    print(f"Resultados ({result.total} jogos):")
    print(f"  Modelo A: {result.wins_a} vitórias ({result.win_rate_a:.1%})")
    print(f"  Modelo B: {result.wins_b} vitórias ({result.win_rate_b:.1%})")
    print(f"  Empates:  {result.draws}")
    print("=" * 50)

    if args.model:
        if result.win_rate_a > 0.55:
            print("O modelo treinado é SUPERIOR ao baseline!")
        elif result.win_rate_a > 0.45:
            print("Desempenho similar ao baseline.")
        else:
            print("O modelo treinado é INFERIOR ao baseline.")


if __name__ == "__main__":
    main()
