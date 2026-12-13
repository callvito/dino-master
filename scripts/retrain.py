"""Продолжить эволюцию NEAT от готового генома на естественном разгоне."""

from __future__ import annotations

import argparse
import copy
import pickle
from pathlib import Path
from typing import Any

import neat

from dino_master import train

DEFAULT_CONFIG = "src/dino_master/neat_config.ini"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разобрать аргументы ретрейна."""
    parser = argparse.ArgumentParser(
        prog="retrain",
        description="Продолжить эволюцию генома NEAT на скорости 6 -> 13",
    )
    parser.add_argument("--base", default="models/best.pkl")
    parser.add_argument("--out", default="models/retrained.pkl")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--population", type=int, default=200)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--aggregate",
        choices=("mean", "min"),
        default="min",
        help="mean — средний fitness, min — худший эпизод",
    )
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    for name in ("population", "generations", "max_steps", "episodes"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} должно быть положительным")
    return args


def load_config(path: str, population: int) -> neat.Config:
    """Создать NEAT-конфигурацию на нужный размер популяции."""
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        path,
    )
    config.pop_size = population
    return config


def clone_population(
    base: Any, config: neat.Config, size: int
) -> dict[int, Any]:
    """Создать популяцию из копий базового генома с мутациями.

    Нулевой геном остаётся без изменений, остальные получают по одной
    случайной мутации. Так эволюция стартует не с нуля, а с уже умеющего
    играть генома.
    """
    max_innovation_number = max_innovation(base)
    config.genome_config.innovation_tracker = neat.InnovationTracker(
        max_innovation_number
    )
    population: dict[int, Any] = {}
    for key in range(size):
        genome = copy.deepcopy(base)
        genome.key = key
        genome.fitness = None
        if key:
            genome.mutate(config.genome_config)
        population[key] = genome
    return population


def max_innovation(genome: Any) -> int:
    """Вернуть наибольший innovation number генома."""
    return max(
        (connection.innovation for connection in genome.connections.values()),
        default=0,
    )


def main(argv: list[str] | None = None) -> None:
    """Запустить ретрейн и сохранить лучший геном."""
    args = parse_args(argv)
    config = load_config(args.config, args.population)

    with Path(args.base).open("rb") as handle:
        base = pickle.load(handle)

    genomes = clone_population(base, config, args.population)
    species = neat.DefaultSpeciesSet(
        config.species_set_config, neat.reporting.ReporterSet()
    )
    species.speciate(config, genomes, 0)
    population = neat.Population(config, initial_state=(genomes, species, 0))
    # DefaultReproduction создаёт свой трекер с нуля. Продолжаем нумерацию
    # после базового генома, иначе новые мутации получат занятые номера.
    population.reproduction.innovation_tracker = neat.InnovationTracker(
        max_innovation(base)
    )
    population.add_reporter(train.BestGenomeReporter(args.out))

    def evaluate(genomes: list[tuple[int, Any]], cfg: Any) -> None:
        fitness_by_key: dict[int, list[float]] = {key: [] for key, _ in genomes}
        steps_by_key: dict[int, list[int]] = {key: [] for key, _ in genomes}
        clears_by_key: dict[int, list[int]] = {key: [] for key, _ in genomes}
        for episode in range(args.episodes):
            fitnesses, stats = train.run_sim_episode(
                genomes,
                cfg,
                max_steps=args.max_steps,
                speed=None,
                seed=args.seed + population.generation * args.episodes + episode,
            )
            for (key, _genome), fitness, (steps, clears) in zip(
                genomes, fitnesses, stats, strict=True
            ):
                fitness_by_key[key].append(fitness)
                steps_by_key[key].append(steps)
                clears_by_key[key].append(clears)

        mean_steps: list[int] = []
        mean_clears: list[int] = []
        for key, genome in genomes:
            values = fitness_by_key[key]
            # min не даёт выжить за счёт удачного потока препятствий.
            genome.fitness = (
                min(values) + 0.001 * sum(values)
                if args.aggregate == "min"
                else sum(values) / len(values)
            )
            mean_steps.append(round(sum(steps_by_key[key]) / len(values)))
            mean_clears.append(round(sum(clears_by_key[key]) / len(values)))
        train._record_stats(genomes, mean_steps, mean_clears)

    best = population.run(evaluate, args.generations)
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        pickle.dump(best, handle)
    print(f"готово: геном={best.key} fitness={best.fitness:.0f} файл={target}")


if __name__ == "__main__":
    main()
