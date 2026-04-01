"""
Configuração do bot via variáveis de ambiente ou .env.
"""
from __future__ import annotations

from pydantic_settings import BaseSettings


class Config(BaseSettings):
    url: str = "https://lidraughts.org"
    move_time_ms: int = 5000
    headless: bool = False
    log_level: str = "INFO"
    tt_size_mb: int = 64

    # Motor de IA neural (MCTS + NN)
    # use_nn=True   → MCTSSearcher com NNEvaluator
    # use_nn=False  → Searcher alfa-beta clássico (padrão)
    use_nn: bool = False
    nn_model_path: str = "checkpoints/model_latest.pt"
    nn_device: str = "cpu"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}
