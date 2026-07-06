import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(Exception):
    pass


@dataclass
class Config:
    vault: Path
    db_path: Path
    ollama_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    chat_model: str = "qwen2.5:3b"
    claude_model: str = "claude-sonnet-5"
    k: int = 6

    @property
    def vault_name(self) -> str:
        return self.vault.name


def resolve_config(vault_arg: str | None = None, db_arg: str | None = None) -> Config:
    raw = vault_arg or os.environ.get("RAGVAULT_VAULT")
    if not raw:
        raise ConfigError("No vault set — pass --vault PATH or set RAGVAULT_VAULT")
    vault = Path(raw).expanduser().resolve()
    if not vault.is_dir():
        raise ConfigError(f"Vault not found: {vault}")
    db_path = Path(db_arg).expanduser() if db_arg else vault / ".ragvault" / "index.db"
    return Config(vault=vault, db_path=db_path)
