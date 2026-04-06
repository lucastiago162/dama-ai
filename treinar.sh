#!/usr/bin/env bash
# Inicia o treino da IA com até 20 workers de self-play.
# Execute da raiz do projeto: bash treinar.sh

python scripts/train.py \
    --workers 20 \
    --iterations 10000 \
    --games 50 \
    --ms 400 \
    --device cpu \
    --log-level WARNING
