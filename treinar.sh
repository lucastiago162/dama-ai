#!/usr/bin/env bash
# Inicia o treino da IA com até 20 workers de self-play.
# Execute da raiz do projeto: bash treinar.sh

python scripts/train.py \
    --workers 20 \
    --iterations 10000 \
    --games 100 \
    --ms 200 \
    --device cpu \
    --log-level WARNING


python scripts/train.py \
    --workers 10 \
    --iterations 10000 \
    --games 100 \
    --ms 200 \
    --device cpu \
    --log-level WARNING