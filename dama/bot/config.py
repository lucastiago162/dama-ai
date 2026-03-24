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

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}
