# dino-master

Бот для Chrome Dino на нейросети NEAT. Обучение идёт в Python-симуляторе, готовая модель играет в настоящей игре в Chrome или Chromium.

## Скачать и запустить

Нужны Linux, [uv](https://docs.astral.sh/uv/) и Chrome/Chromium. Если браузера нет:

```bash
uv run playwright install chromium
```

```bash
git clone https://github.com/callvito/dino-master.git
cd dino-master
uv sync
uv run dino-spectate --genome models/best.pkl
```

Остановка — `Ctrl+C`. Без окна браузера:

```bash
uv run dino-spectate --genome models/best.pkl --headless
```

## Возможности

- обучает популяцию нейросетей и отбирает лучшие;
- распознаёт ближайшие препятствия и оценивает время до столкновения;
- использует прыжок, приседание и быстрое приземление;
- сохраняет лучший геном в `models/best.pkl`;
- играет в Chrome Dino через Playwright, умеет работать без окна (`--headless`).

## Параметры запуска

- `--speed` — фиксированная скорость; без него разгон 6 → 13, как в оригинале;
- `--step-delay` — пауза между шагами, `0.016` — примерно 60 FPS;
- `--headless` — без окна браузера.

```bash
uv run dino-spectate --genome models/best.pkl --speed 13 --step-delay 0.016
```

## Обучение

Дообучение готового генома:

```bash
uv run python scripts/retrain.py --base models/best.pkl --out models/retrained.pkl \
  --population 200 --generations 30 --max-steps 5000 --episodes 4
```

Обучение с нуля:

```bash
uv run dino-train --generations 100 --population 750 --max-steps 40000 \
  --episodes-per-gen 5 --best models/best.pkl
```

## Проверка модели

```bash
uv run dino-eval --genome models/best.pkl --episodes 3 --max-steps 40000 --out eval.json
```
