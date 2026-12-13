"""Показ обученного генома NEAT в настоящей игре Chrome Dino.

Порядок работы:
1. Разобрать аргументы командной строки.
2. Создать NEAT-конфигурацию из ``neat_config.ini``.
3. Открыть Chrome через Playwright и дождаться загрузки игры.
4. В бесконечном цикле играть эпизоды, перечитывая геном с диска.

Геном читается перед каждым эпизодом. Поэтому окно можно не закрывать
во время обучения: как только ``models/best.pkl`` обновится, следующий
эпизод пойдёт уже с новой сетью.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
from pathlib import Path
from typing import Any

import neat
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

from . import evaluate as browser_game

DEFAULT_GENOME = "models/best.pkl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разобрать аргументы командной строки ``dino-spectate``."""
    parser = argparse.ArgumentParser(
        prog="dino-spectate",
        description="Показ лучшего генома NEAT в реальной игре",
    )
    parser.add_argument("--genome", default=DEFAULT_GENOME)
    parser.add_argument("--url", default=browser_game.DEFAULT_URL)
    parser.add_argument("--config", default=str(browser_game.DEFAULT_CONFIG))
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument(
        "--step-delay",
        type=float,
        default=0.0,
        help="Пауза между шагами, секунды; 0 — без паузы",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="Фиксированная скорость; по умолчанию разгон 6..13",
    )
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args(argv)
    if args.max_steps < 1:
        parser.error("--max-steps должно быть положительным")
    if args.step_delay < 0:
        parser.error("--step-delay не может быть отрицательным")
    if args.speed is not None and args.speed <= 0:
        parser.error("--speed должно быть положительным")
    return args


async def run_spectator(
    page: Any, config: neat.Config, args: argparse.Namespace
) -> None:
    """Играть эпизоды, пока пользователь не остановит процесс.

    Цикл бесконечный: геном перечитывается каждый раз, чтобы подхватывать
    обновления ``best.pkl`` от параллельного обучения.
    """
    genome_path = Path(args.genome)
    while True:
        if not genome_path.is_file():
            print(f"ожидание {genome_path}")
            await browser_game.pause(2.0)
            continue

        loaded = browser_game.load_genome(genome_path, config)
        if loaded is None:
            # Файл могут дописывать прямо сейчас — повторяем попытку.
            await browser_game.pause(2.0)
            continue
        genome, network = loaded

        steps, status = await browser_game.run_episode(
            page,
            genome,
            network,
            max_steps=args.max_steps,
            step_delay=args.step_delay,
            speed=args.speed,
        )
        print(f"геном={getattr(genome, 'key', '?')} шаги={steps} статус={status}")
        await browser_game.pause(0.5)


async def run_browser_session(
    args: argparse.Namespace, config: neat.Config
) -> None:
    """Запустить Chrome, открыть игру и показывать геном до закрытия окна."""
    async with async_playwright() as playwright:
        context = await browser_game.launch_browser(
            playwright,
            headless=bool(args.headless or browser_game.HEADLESS),
        )
        try:
            page = await browser_game.open_game_page(context, args.url)
            await run_spectator(page, config, args)
        finally:
            with contextlib.suppress(PlaywrightError):
                await context.close()


async def main(argv: list[str] | None = None) -> None:
    """Открыть игру и показывать геном, перезапуская Chrome после закрытия."""
    args = parse_args(argv)
    config = browser_game.build_config(args.config)
    while True:
        try:
            await run_browser_session(args, config)
        except PlaywrightError as error:
            # Окно закрыли вручную или Chrome упал — открываем заново.
            print(f"Chrome закрыт или недоступен: {error}")
            print("перезапуск через 2 секунды; Ctrl+C — выход")
            await browser_game.pause(2.0)


def cli() -> None:
    """Точка входа консольной команды ``dino-spectate``."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nостановлено пользователем")


if __name__ == "__main__":
    cli()
