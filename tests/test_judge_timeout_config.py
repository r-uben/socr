"""Page-judge timeout configuration (CLI, env, YAML) and HTTP wiring."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from socr.cli import build_config
from socr.core.config import (
    JUDGE_TIMEOUT_ENV_VAR,
    PAGE_JUDGE_TIMEOUT_SEC_DEFAULT,
    PipelineConfig,
)
import socr.judge.ollama_judge as ollama_judge_module
from socr.judge.ollama_judge import DEFAULT_JUDGE_TIMEOUT_SEC, OllamaVisionJudge


def test_default_matches_judge_module_constant() -> None:
    assert PAGE_JUDGE_TIMEOUT_SEC_DEFAULT == DEFAULT_JUDGE_TIMEOUT_SEC


def test_yaml_value_survives_without_env_or_cli(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(JUDGE_TIMEOUT_ENV_VAR, raising=False)
    cfg_path = tmp_path / "socr.yaml"
    cfg_path.write_text("judge_timeout_sec: 240.0\n", encoding="utf-8")
    config = build_config(config_path=cfg_path)
    assert config.judge_timeout_sec == 240.0


def test_env_overrides_yaml(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "socr.yaml"
    cfg_path.write_text("judge_timeout_sec: 240.0\n", encoding="utf-8")
    monkeypatch.setenv(JUDGE_TIMEOUT_ENV_VAR, "360")
    config = build_config(config_path=cfg_path)
    assert config.judge_timeout_sec == 360.0


def test_cli_overrides_env_and_yaml(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "socr.yaml"
    cfg_path.write_text("judge_timeout_sec: 240.0\n", encoding="utf-8")
    monkeypatch.setenv(JUDGE_TIMEOUT_ENV_VAR, "360")
    with patch("socr.cli._explicitly_given", side_effect=lambda name: name == "judge_timeout"):
        config = build_config(config_path=cfg_path, judge_timeout=600.0)
    assert config.judge_timeout_sec == 600.0


def test_cli_default_does_not_clobber_yaml(tmp_path: Path, monkeypatch) -> None:
    """An omitted --judge-timeout must not reset a profile value to the Click default."""
    cfg_path = tmp_path / "socr.yaml"
    cfg_path.write_text("judge_timeout_sec: 240.0\n", encoding="utf-8")
    monkeypatch.delenv(JUDGE_TIMEOUT_ENV_VAR, raising=False)
    config = build_config(config_path=cfg_path)
    assert config.judge_timeout_sec == 240.0


def test_build_page_judge_passes_config_timeout_to_ollama(monkeypatch) -> None:
    import importlib.util

    wiring = Path(__file__).resolve().parents[1] / "tests" / "test_judge_wiring_gh133.py"
    spec = importlib.util.spec_from_file_location("test_judge_wiring_gh133", wiring)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setattr(ollama_judge_module, "run_killable", mod._run_killable_inprocess)
    monkeypatch.setattr(ollama_judge_module, "_host_reachable", lambda *a, **k: True)
    mod._stub_generate(monkeypatch, ["minicpm-v:8b"])
    pipe = mod._pipeline()
    pipe.config.judge_timeout_sec = 456.0
    state = mod._State()

    built_timeout: list[float] = []
    real_init = OllamaVisionJudge.__init__

    def _spy(self, *args, **kwargs):
        built_timeout.append(float(kwargs.get("timeout", args[2] if len(args) > 2 else 0)))
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(OllamaVisionJudge, "__init__", _spy)
    pipe._build_page_judge(state)

    assert built_timeout, "expected at least one OllamaVisionJudge construction"
    assert all(t == 456.0 for t in built_timeout)


def test_post_generate_receives_config_timeout(tmp_path: Path, monkeypatch) -> None:
    seen: list[float] = []
    image = tmp_path / "p.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")

    def _fake_post(host, model, prompt, image_b64, timeout):
        seen.append(timeout)
        return '{"faithful": true, "issues": [], "confidence": 1.0}'

    monkeypatch.setattr("socr.judge.ollama_judge._post_generate", _fake_post)
    monkeypatch.setattr(
        "socr.judge.ollama_judge.run_killable",
        lambda spec, timeout: _fake_post(*spec.args),
    )

    judge = OllamaVisionJudge(model="m", timeout=789.0)
    judge.judge(image, "text")

    assert seen == [789.0]


def test_invalid_env_raises() -> None:
    config = PipelineConfig()
    with patch.dict(os.environ, {JUDGE_TIMEOUT_ENV_VAR: "not-a-number"}):
        with pytest.raises(ValueError, match=JUDGE_TIMEOUT_ENV_VAR):
            config.apply_judge_timeout_env()
