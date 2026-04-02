"""
Exporta modelo PyTorch para ONNX (para produção sem PyTorch).

Uso:
    python scripts/export_onnx.py --input models/best.pt --output models/best.onnx
"""
from __future__ import annotations

import argparse

import torch

from dama.nn.model import DamaNet


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta modelo para ONNX")
    parser.add_argument("--input",  required=True, help="Checkpoint PyTorch (.pt)")
    parser.add_argument("--output", required=True, help="Arquivo de saída (.onnx)")
    args = parser.parse_args()

    checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
    model_kwargs = checkpoint.get("model_kwargs", {})
    model = DamaNet(**model_kwargs)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy_input = torch.randn(1, 6, 8, 8)

    torch.onnx.export(
        model,
        dummy_input,
        args.output,
        input_names=["position"],
        output_names=["policy_logits", "value"],
        dynamic_axes={
            "position": {0: "batch"},
            "policy_logits": {0: "batch"},
            "value": {0: "batch"},
        },
        opset_version=17,
    )

    print(f"Modelo exportado para {args.output}")


if __name__ == "__main__":
    main()
