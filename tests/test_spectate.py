"""Тесты запуска бота: аргументы CLI и загрузка генома."""

from __future__ import annotations

import pickle
from pathlib import Path

import neat
import pytest

from dino_master import evaluate, spectate

CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "dino_master" / "neat_config.ini"
)


def test_parse_args_defaults() -> None:
    args = spectate.parse_args([])
    assert args.genome == "models/best.pkl"
    assert args.max_steps == 40000
    assert args.step_delay == pytest.approx(0.0)
    assert args.headless is False
    assert args.speed is None


@pytest.mark.parametrize(
    "argv",
    [
        ["--max-steps", "0"],
        ["--step-delay", "-1"],
        ["--speed", "0"],
    ],
)
def test_parse_args_rejects_invalid_values(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        spectate.parse_args(argv)


def test_build_config_reads_expected_inputs() -> None:
    config = evaluate.build_config(CONFIG_PATH)
    assert config.genome_config.num_inputs == 24
    assert config.genome_config.num_outputs == 3


def test_load_genome_returns_none_for_missing_file(tmp_path: Path) -> None:
    config = evaluate.build_config(CONFIG_PATH)
    assert evaluate.load_genome(tmp_path / "missing.pkl", config) is None


def test_find_chrome_executable_prefers_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "chrome.exe"
    fake.write_text("", encoding="utf-8")
    monkeypatch.setenv("DINO_CHROME_EXECUTABLE", str(fake))
    assert evaluate.find_chrome_executable() == str(fake)


def test_load_genome_builds_network(tmp_path: Path) -> None:
    config = evaluate.build_config(CONFIG_PATH)
    config.genome_config.innovation_tracker = neat.InnovationTracker()
    genome = neat.DefaultGenome(1)
    genome.configure_new(config.genome_config)
    path = tmp_path / "genome.pkl"
    with path.open("wb") as handle:
        pickle.dump(genome, handle)

    loaded_genome, network = evaluate.load_genome(path, config)

    assert loaded_genome is not None
    assert loaded_genome.key == 1
    assert len(network.activate([0.0] * 24)) == 3
