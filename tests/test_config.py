import pytest

from ragvault.config import ConfigError, resolve_config


def test_flag_beats_env(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGVAULT_VAULT", "/nowhere")
    cfg = resolve_config(str(tmp_path))
    assert cfg.vault == tmp_path
    assert cfg.db_path == tmp_path / ".ragvault" / "index.db"


def test_env_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGVAULT_VAULT", str(tmp_path))
    cfg = resolve_config(None)
    assert cfg.vault == tmp_path
    assert cfg.vault_name == tmp_path.name


def test_missing_vault_raises(monkeypatch):
    monkeypatch.delenv("RAGVAULT_VAULT", raising=False)
    with pytest.raises(ConfigError, match="RAGVAULT_VAULT"):
        resolve_config(None)


def test_nonexistent_vault_raises(monkeypatch):
    monkeypatch.delenv("RAGVAULT_VAULT", raising=False)
    with pytest.raises(ConfigError, match="not found"):
        resolve_config("/definitely/not/a/dir")


def test_db_override(tmp_path):
    cfg = resolve_config(str(tmp_path), db_arg=str(tmp_path / "custom.db"))
    assert cfg.db_path == tmp_path / "custom.db"
