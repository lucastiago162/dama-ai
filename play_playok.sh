#!/bin/bash
cd "$(dirname "$0")"

USE_NN=true \
NN_MODEL_PATH=checkpoints_v2/model_latest.pt \
python3 scripts/play.py --url https://www.playok.com/pt/damas/
