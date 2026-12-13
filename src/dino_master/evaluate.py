"""Проверка сохранённого генома NEAT на реальной игре Chrome Dino."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import pickle
import shutil
from pathlib import Path
from typing import Any

import neat
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

from . import features

DEFAULT_URL = "https://wayou.github.io/t-rex-runner/"
DEFAULT_CONFIG = Path(__file__).with_name("neat_config.ini")
DEFAULT_GENOME = "models/best.pkl"
PROFILE_DIR = Path(".chrome_profiles_eval")
HEADLESS = os.environ.get("DINO_HEADLESS") == "1"


def chrome_candidates() -> list[Path]:
    """Собрать типичные пути установки Chrome и явный путь из окружения."""
    candidates: list[Path] = []
    env = os.environ.get("DINO_CHROME_EXECUTABLE")
    if env:
        candidates.append(Path(env))
    if os.name == "nt":
        program_files = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        program_files_x86 = Path(
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
        )
        candidates.extend(
            [
                program_files / "Google/Chrome/Application/chrome.exe",
                program_files_x86 / "Google/Chrome/Application/chrome.exe",
            ]
        )
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            candidates.append(
                Path(local_app_data) / "Google/Chrome/Application/chrome.exe"
            )
    candidates.extend(
        [
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            Path.home() / ".cache" / "dino-chrome" / "chrome",
        ]
    )
    return candidates


def find_chrome_executable() -> str:
    """Найти Chrome: явный путь, стандартные папки, затем PATH."""
    for candidate in chrome_candidates():
        if candidate.is_file():
            return str(candidate)
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError(
        "Chrome не найден; установите Chrome или задайте DINO_CHROME_EXECUTABLE"
    )


def build_config(config_path: str | Path) -> neat.Config:
    """Создать NEAT-конфигурацию из ini-файла."""
    return neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_path),
    )


def load_genome(genome_path: str | Path, config: neat.Config) -> tuple[Any, Any] | None:
    """Прочитать геном из pickle и собрать сеть.

    Возвращает ``None``, если файл отсутствует или записан не полностью:
    во время обучения ``best.pkl`` может обновляться параллельно.
    """
    path = Path(genome_path)
    try:
        with path.open("rb") as handle:
            genome = pickle.load(handle)
        network = neat.nn.FeedForwardNetwork.create(genome, config)
    except Exception as error:
        # Битый или недописанный pickle — штатная ситуация при живом обучении.
        print(f"не удалось загрузить {path}: {error}")
        return None
    return genome, network


START_GAME_SCRIPT = """(fixedSpeed) => {
  const Runner = window.Runner;
  const r = Runner && Runner.instance_;
  if (!r) return false;
  const message = document.getElementById("messageBox");
  if (message) message.style.display = "none";
  if (typeof r.stop === "function") r.stop();
  r.paused = false;
  r.crashed = false;
  r.restart();
  // Без fixedSpeed игра ускоряется сама: 6 → 13.
  if (fixedSpeed) r.setSpeed(fixedSpeed);
  r.activated = true;
  r.playingIntro = false;
  if (r.tRex) {
    r.tRex.playingIntro = false;
    r.tRex.xPos = 50;
  }
  if (r.containerEl) {
    r.containerEl.style.width = r.dimensions.WIDTH + "px";
    r.containerEl.style.height = r.dimensions.HEIGHT + "px";
  }
  if (!r.playing && typeof r.play === "function") r.play();
  r.update();
  return Boolean(r.playing);
}"""

OBSERVATION_SCRIPT = """() => {
  const runner = window.Runner && window.Runner.instance_;
  if (!runner) return {status: "NO_RUNNER"};
  if (runner.crashed) return {status: "DEAD"};
  if (!runner.playing) return {status: "NOT_PLAYING"};
  const dino = runner.tRex;
  const currentSpeed = runner.currentSpeed || 0;
  const obstacles = (runner.horizon && runner.horizon.obstacles) || [];
  const ahead = obstacles.filter(
    (obstacle) => obstacle.xPos + (obstacle.width || 0) > dino.xPos
  );
  ahead.sort((left, right) => left.xPos - right.xPos);
  const describe = (obstacle) => {
    const config = obstacle.typeConfig || null;
    const offset = typeof obstacle.speedOffset === "number" ? obstacle.speedOffset : 0;
    if (!obstacle.__dinoId) {
      obstacle.__dinoId = (window.__dinoObstacleId || 0) + 1;
      window.__dinoObstacleId = obstacle.__dinoId;
    }
    return {
      id: obstacle.__dinoId,
      distance: obstacle.xPos - dino.xPos,
      type: config ? config.type : null,
      yPos: typeof obstacle.yPos === "number" ? obstacle.yPos : null,
      width: typeof obstacle.width === "number" ? obstacle.width : 0,
      speed: currentSpeed + offset
    };
  };
  const empty = {id: null, distance: 1000, type: null, yPos: null, width: 0, speed: currentSpeed};
  return {
    status: "OK",
    first: ahead.length > 0 ? describe(ahead[0]) : empty,
    second: ahead.length > 1 ? describe(ahead[1]) : empty,
    speed: currentSpeed,
    dino: {
      jumping: Boolean(dino.jumping),
      ducking: Boolean(dino.ducking),
      yPos: typeof dino.yPos === "number" ? dino.yPos : 0,
      speedDrop: Boolean(dino.speedDrop)
    }
  };
}"""


async def launch_browser(playwright: Any, *, headless: bool) -> Any:
    """Запустить Chrome с постоянным профилем и без троттлинга фоновой вкладки."""
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    # Эти флаги не дают Chrome затормозить/остановить rAF в неактивном окне.
    args = [
        "--window-size=960,540",
        "--disable-gpu",
        "--mute-audio",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-timer-throttling",
        "--disable-backgrounding-occluded-windows",
        "--disable-renderer-backgrounding",
        "--disable-features=CalculateNativeWinOcclusion,IntensiveWakeUpThrottling",
    ]
    kwargs: dict[str, Any] = {
        "user_data_dir": str(PROFILE_DIR),
        "headless": headless,
        "no_viewport": True,
        "args": args,
        # Без этого Playwright добавляет --no-sandbox, и Chrome показывает
        # предупреждение о неподдерживаемом флаге.
        "chromium_sandbox": True,
    }
    with contextlib.suppress(RuntimeError):
        # Системного Chrome нет — Playwright возьмёт свой Chromium,
        # если выполнен `uv run playwright install chromium`.
        kwargs["executable_path"] = find_chrome_executable()
    try:
        return await playwright.chromium.launch_persistent_context(**kwargs)
    except PlaywrightError as error:
        if not kwargs.get("chromium_sandbox"):
            raise
        # В контейнерах и под root Linux sandbox часто запрещён.
        print(f"Chrome не смог включить sandbox ({error}); запускаю без него")
        kwargs["chromium_sandbox"] = False
        return await playwright.chromium.launch_persistent_context(**kwargs)


async def wait_for_game(page: Any) -> None:
    """Дождаться, пока игра создаст контейнер и будет готова к шагам."""
    await page.wait_for_function(
        "() => {"
        "  const r = window.Runner && window.Runner.instance_;"
        "  return !!(r && r.containerEl);"
        "}",
        timeout=30_000,
    )


async def focus_page(context: Any, page: Any) -> None:
    """Не дать Chrome усыпить вкладку с игрой."""
    with contextlib.suppress(Exception):
        cdp = await context.new_cdp_session(page)
        await cdp.send("Emulation.setFocusEmulationEnabled", {"enabled": True})
        await cdp.send("Page.setWebLifecycleState", {"state": "active"})


async def style_game_page(page: Any) -> None:
    """Увеличить игру и убрать лишнюю прокрутку страницы."""
    with contextlib.suppress(Exception):
        await page.evaluate(
            "document.body.style.zoom = '1.5';"
            "document.body.style.overflow = 'hidden';"
        )


async def pause(seconds: float) -> None:
    """Пауза между шагами; отдельная функция упрощает замену в тестах."""
    await asyncio.sleep(seconds)


async def open_game_page(context: Any, url: str) -> Any:
    """Открыть игру в первой вкладке Chrome и подготовить страницу к работе."""
    page = context.pages[0] if context.pages else await context.new_page()
    await page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    await wait_for_game(page)
    await focus_page(context, page)
    await style_game_page(page)
    return page


async def start_game(page: Any, speed: float | None = None) -> bool:
    """Запустить игру: JS-старт, затем клавиатура и клик как запасные варианты."""
    started = bool(await page.evaluate(START_GAME_SCRIPT, speed))
    if started:
        await pause(0.3)
        return True
    await page.keyboard.press("Space")
    await pause(1.0)
    started = bool(await page.evaluate(START_GAME_SCRIPT, speed))
    if started:
        return True
    await page.locator("canvas").first.click(timeout=1000)
    await page.keyboard.press("Space")
    await pause(1.0)
    return bool(await page.evaluate(START_GAME_SCRIPT, speed))


async def get_observation(page: Any) -> tuple[dict[str, Any] | None, str]:
    """Снять состояние игры со страницы.

    Возвращает пару ``(наблюдение, статус)``. Наблюдение равно ``None``,
    если игра мертва, ещё не запущена или вернула ошибку.
    """
    try:
        obs = await page.evaluate(OBSERVATION_SCRIPT)
    except Exception:
        return None, "ERROR"
    if not isinstance(obs, dict):
        return None, "ERROR"
    status = str(obs.get("status", "ERROR"))
    return (obs if status == "OK" else None), status


async def apply_action(
    page: Any, action: int, duck_held: bool, jump_held: bool
) -> tuple[bool, bool]:
    """Передать действие в игру.

    ``0`` — отпустить клавиши, ``1`` — прыжок, ``2`` — присед.
    Прыжок удерживается, пока динозавр в воздухе: в Chrome Dino короткий
    тап даёт низкий прыжок, а симулятор обучался на полном.
    Возвращает новое состояние удержания (присед, прыжок).
    """
    if action == 2:
        if not duck_held:
            await page.keyboard.down("ArrowDown")
        return True, jump_held
    if duck_held:
        await page.keyboard.up("ArrowDown")
        duck_held = False
    if action == 1 and not jump_held:
        await page.keyboard.down("Space")
        jump_held = True
    return duck_held, jump_held


async def run_episode(
    page: Any,
    genome: Any,
    network: Any,
    *,
    max_steps: int,
    step_delay: float,
    speed: float | None = None,
) -> tuple[int, str]:
    """Сыграть один эпизод и вернуть число шагов и финальный статус."""
    if not await start_game(page, speed):
        return 0, "NOT_PLAYING"
    obs, status = await get_observation(page)
    if obs is None:
        return 0, status
    steps = 0
    duck_remaining = 0
    duck_held = False
    jump_held = False
    jump_cooldown = 0
    try:
        # Один шаг = observation → features → network → action.
        for _ in range(max_steps):
            values = features.observation_features(obs)
            valid = features.valid_actions(obs)
            if jump_cooldown > 0:
                valid = [action for action in valid if action != 1] or [0]
            outputs = list(network.activate(values))
            raw = max(valid, key=lambda action: float(outputs[action]))
            action, duck_remaining = features.resolve_action(raw, duck_remaining)
            jump_cooldown = (
                features.JUMP_COOLDOWN_STEPS
                if action == 1
                else max(0, jump_cooldown - 1)
            )
            duck_held, jump_held = await apply_action(
                page, action, duck_held, jump_held
            )
            await pause(step_delay)
            next_obs, next_status = await get_observation(page)
            steps += 1
            if (
                next_obs is not None
                and jump_held
                and not next_obs["dino"]["jumping"]
            ):
                # Приземлились — отпускаем Space, чтобы следующий прыжок
                # начался с нового keydown.
                await page.keyboard.up("Space")
                jump_held = False
            if next_obs is None:
                # Игра сама встаёт на паузу, когда окно Chrome теряет фокус.
                # Пробуем продолжить эпизод, а не завершать его.
                if next_status == "NOT_PLAYING" and await start_game(page, speed):
                    next_obs, next_status = await get_observation(page)
                if next_obs is None:
                    return steps, next_status
            obs = next_obs
    finally:
        # Не оставляем клавиши зажатыми после смерти/исключения.
        with contextlib.suppress(Exception):
            if duck_held:
                await page.keyboard.up("ArrowDown")
            if jump_held:
                await page.keyboard.up("Space")
    return steps, "MAX_STEPS"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разобрать аргументы командной строки ``dino-eval``."""
    parser = argparse.ArgumentParser(
        prog="dino-eval",
        description="Проверка генома NEAT на реальной игре Chrome Dino",
    )
    parser.add_argument("--genome", default=DEFAULT_GENOME)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--step-delay", type=float, default=0.0)
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="Фиксированная скорость; по умолчанию разгон 6..13",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--out", default="eval.json")
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes должно быть положительным")
    if args.max_steps < 1:
        parser.error("--max-steps должно быть положительным")
    if args.step_delay < 0:
        parser.error("--step-delay не может быть отрицательным")
    if args.speed is not None and args.speed <= 0:
        parser.error("--speed должно быть положительным")
    return args


async def main(argv: list[str] | None = None) -> None:
    """Проверить геном в реальной игре и сохранить статистику в JSON."""
    args = parse_args(argv)
    config = build_config(args.config)
    loaded = load_genome(args.genome, config)
    if loaded is None:
        raise SystemExit(f"не удалось загрузить геном: {args.genome}")
    genome, network = loaded
    results: list[dict[str, Any]] = []

    async with async_playwright() as playwright:
        context = await launch_browser(
            playwright, headless=bool(args.headless or HEADLESS)
        )
        try:
            page = await open_game_page(context, args.url)
            for episode in range(1, args.episodes + 1):
                steps, status = await run_episode(
                    page,
                    genome,
                    network,
                    max_steps=args.max_steps,
                    step_delay=args.step_delay,
                    speed=args.speed,
                )
                result = {
                    "episode": episode,
                    "genome": getattr(genome, "key", None),
                    "steps": steps,
                    "status": status,
                }
                results.append(result)
                print(json.dumps(result))
        finally:
            await context.close()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    failed = [item for item in results if item["status"] not in {"DEAD", "MAX_STEPS"}]
    if failed:
        raise SystemExit(1)


def cli() -> None:
    """Точка входа консольной команды ``dino-eval``."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nостановлено пользователем")


if __name__ == "__main__":
    cli()
