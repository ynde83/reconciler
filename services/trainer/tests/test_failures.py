import signal
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[3] / "scripts"))

from test_publish import RUN, FakeS3, cfg, datasets
from trainer import main as trainer_main
from trainer.main import (
    DEFAULT_SLOW_SEC,
    EXIT_FAILED,
    EXIT_TERMINATED,
    handle_sigterm,
    load_config,
    run,
)

GATE_F1 = 0.80
SLOW_SEC = 7

ENV = {
    "RUN_ID": "run-0002",
    "DATASET_URI": "s3://datasets/incoming/latest.parquet",
    "S3_ENDPOINT": "http://minio:9000",
    "S3_ACCESS_KEY": "key",
    "S3_SECRET_KEY": "secret",
}


# set the required env for load_config
def set_env(monkeypatch) -> None:
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    for name in ("FAIL_INJECT", "FAIL_SLOW_SEC", "BOOTSTRAP"):
        monkeypatch.delenv(name, raising=False)


# s3 with base data and a bootstrapped champion
def s3_with_champion():
    s3 = FakeS3(datasets())
    run(cfg("run-0001", "base/train.parquet", True), s3)
    s3.puts.clear()
    return s3


# config of the incoming run with extra fields
def incoming_cfg(**extra) -> dict:
    return {**cfg("run-0002", "incoming/latest.parquet", False), **extra}


def test_exception_raises_and_writes_nothing():
    s3 = s3_with_champion()
    with pytest.raises(RuntimeError, match="FAIL_INJECT=exception"):
        run(incoming_cfg(fail_inject="exception"), s3)
    assert s3.puts == []


def test_main_returns_1_on_injected_exception(monkeypatch):
    set_env(monkeypatch)
    monkeypatch.setenv("FAIL_INJECT", "exception")
    s3 = s3_with_champion()
    monkeypatch.setattr(trainer_main, "make_s3", lambda cfg: s3)
    # keep the real sigterm handler out of the pytest process
    handlers = {}
    monkeypatch.setattr(trainer_main.signal, "signal", handlers.__setitem__)
    assert trainer_main.main() == EXIT_FAILED
    assert signal.SIGTERM in handlers
    assert s3.puts == []


def test_badmodel_writes_metrics_with_low_candidate():
    s3 = s3_with_champion()
    run(incoming_cfg(fail_inject="badmodel"), s3)
    assert s3.puts[-1] == f"{RUN}/metrics.json"
    assert s3.json(f"{RUN}/metrics.json")["candidate"] < GATE_F1


def test_slow_sleeps_for_configured_seconds(monkeypatch):
    sleeps = []
    monkeypatch.setattr(trainer_main.time, "sleep", sleeps.append)
    s3 = s3_with_champion()
    run(incoming_cfg(fail_inject="slow", fail_slow_sec=SLOW_SEC), s3)
    assert sleeps == [SLOW_SEC]
    assert f"{RUN}/metrics.json" in s3.puts


def test_config_defaults(monkeypatch):
    set_env(monkeypatch)
    loaded = load_config()
    assert loaded["fail_inject"] == ""
    assert loaded["fail_slow_sec"] == DEFAULT_SLOW_SEC


def test_unknown_fail_inject_is_config_error(monkeypatch):
    set_env(monkeypatch)
    monkeypatch.setenv("FAIL_INJECT", "explode")
    with pytest.raises(RuntimeError, match="FAIL_INJECT"):
        load_config()


def test_fail_inject_with_bootstrap_is_config_error(monkeypatch):
    set_env(monkeypatch)
    monkeypatch.setenv("FAIL_INJECT", "badmodel")
    monkeypatch.setenv("BOOTSTRAP", "true")
    with pytest.raises(RuntimeError, match="BOOTSTRAP"):
        load_config()


def test_sigterm_handler_logs_and_exits_143(capsys):
    with pytest.raises(SystemExit) as exc:
        handle_sigterm("run-0002", 15, None)
    assert exc.value.code == EXIT_TERMINATED
    assert "trainer_terminated" in capsys.readouterr().out
