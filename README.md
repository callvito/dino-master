# dino-master

Бот для Chrome Dino на нейросети NEAT. Обучение идёт в чистом Python-симуляторе,
готовая модель запускается в настоящей игре в Google Chrome или Chromium.

## Что умеет

- обучает популяцию нейросетей и отбирает лучшие;
- распознаёт ближайшие препятствия и оценивает время до столкновения;
- использует прыжок, приседание и быстрое приземление;
- сохраняет лучший геном в `models/best.pkl`;
- играет в настоящей Chrome Dino через Playwright;
- умеет работать без окна браузера (`--headless`).

## Требования

- Python 3.12+ (uv скачает нужную версию сам);
- [uv](https://docs.astral.sh/uv/);
- Chrome, Chromium или Chromium от Playwright;
- доступ в интернет: игра загружается с `https://wayou.github.io/t-rex-runner/`;
- для обычного показа — графическое окружение X11/Wayland.

## Быстрый старт на Linux

### 1. Установить uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

После установки открой новый терминал или выполни:

```bash
source "$HOME/.local/bin/env"
```

### 2. Склонировать проект и поставить зависимости

```bash
git clone https://github.com/callvito/dino-master.git dino-master
cd dino-master
uv sync
```

`uv sync` создаст `.venv` и установит все зависимости, включая Playwright.

### 3. Установить браузер

Вариант A — системный Google Chrome.

Ubuntu/Debian:

```bash
wget https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb
sudo apt install ./google-chrome-stable_current_amd64.deb
```

Fedora:

```bash
sudo dnf install google-chrome-stable
```

Arch:

```bash
sudo pacman -S chromium
```

Вариант B — Chromium от Playwright, если системного Chrome нет:

```bash
uv run playwright install chromium
```

Код сам найдёт Chrome в стандартных местах или в `PATH`. Если браузера нет,
используется Chromium Playwright. Явный путь можно задать переменной:

```bash
export DINO_CHROME_EXECUTABLE=/usr/bin/google-chrome
```

### 4. Запустить бота

```bash
uv run dino-spectate --genome models/best.pkl
```

Откроется окно Chrome, бот начнёт игру. Остановка — `Ctrl+C` в терминале.

Без окна браузера:

```bash
uv run dino-spectate --genome models/best.pkl --headless
```

### Скорость

По умолчанию игра стартует со скорости 6 и разгоняется до 13, как в оригинале:

```bash
uv run dino-spectate --genome models/best.pkl
```

`models/best.pkl` дообучен на естественном разгоне: обычно бот проходит
40 000 шагов, это примерно 12 000 очков. На редких потоках препятствий
эпизод может закончиться раньше — просто дождись следующего.

Для полностью стабильной демонстрации можно зафиксировать скорость 13:

```bash
uv run dino-spectate --genome models/best.pkl --speed 13
```

Параметры:

```bash
uv run dino-spectate --genome models/best.pkl --speed 13 --step-delay 0.016
```

- `--speed` — фиксированная скорость; без него идёт разгон 6 → 13;
- `--step-delay` — пауза между шагами в секундах, `0` — максимально быстро,
  `0.016` — примерно 60 FPS;
- `--headless` — без окна браузера.

## Проверка модели

```bash
uv run dino-eval --genome models/best.pkl --episodes 3 --max-steps 40000 \
  --out eval.json
```

Результаты пишутся в `eval.json`. Для проверки на фиксированной скорости
добавь `--speed 13`.

## Повторное обучение

Продолжить эволюцию текущего генома на естественном разгоне:

```bash
uv run python scripts/retrain.py \
  --base models/best.pkl \
  --out models/retrained.pkl \
  --population 200 \
  --generations 30 \
  --max-steps 5000 \
  --episodes 4
```

`--episodes` задаёт число разных потоков препятствий на поколение,
`--aggregate min` отбирает по худшему эпизоду. Для длинной дистанции
увеличивай `--max-steps` и `--generations`.

Обучение с нуля:

```bash
uv run dino-train --generations 100 --population 750 --max-steps 40000 \
  --episodes-per-gen 5 --best models/best.pkl
```

Лучший геном сохраняется в `models/best.pkl` при новом рекорде fitness.
Обе команды перезаписывают модель, если указать её в `--out` или `--best`.

## Визуализация в Python-симуляторе

Нужен pygame и графическое окружение:

```bash
uv sync --extra viz
uv run dino-visualize --genome models/best.pkl --speed 13
```

Без `--speed` симулятор тоже разгоняется с 6 до 13.

## Решение проблем на Linux

**Chrome не найден**

```bash
which google-chrome chromium chromium-browser
```

Если пусто — установи Chrome или выполни `uv run playwright install chromium`.
Можно указать путь явно:

```bash
export DINO_CHROME_EXECUTABLE=/usr/bin/google-chrome
```

**Ошибка sandbox**

На некоторых машинах и в контейнерах Chrome не может включить sandbox.
Код автоматически повторяет запуск без него. Если Chrome всё равно не
стартует, проверь, что у пользователя есть права на запуск браузера и
свободное место в `/tmp`.

**Нет окна / ошибка DISPLAY**

Для обычного режима нужен графический сеанс. На сервере используй
`--headless`. Для показа через SSH с X11:

```bash
ssh -X user@host
uv run dino-spectate --genome models/best.pkl --speed 13
```

**Шум в терминале**

Сообщения `геном=... шаги=... статус=...` — это статистика эпизодов,
а не ошибки. `DEAD` означает столкновение, `MAX_STEPS` — достигнут лимит шагов.

## Структура проекта

- `models/best.pkl` — обученный геном;
- `src/dino_master/` — симулятор, обучение, признаки, запуск в браузере;
- `src/dino_master/neat_config.ini` — настройки NEAT;
- `scripts/retrain.py` — дообучение готового генома на разгоне;
- `tests/` — автоматические тесты;
- `docs/` — демонстрационная веб-страница и файлы игры;
- `scripts/` — вспомогательные скрипты.

## Примечание

`fitness` — внутренняя оценка качества генома во время обучения. Это не
количество очков в Chrome и не гарантия безошибочной игры. Поведение модели
проверяй через `dino-spectate` или `dino-eval`.

## Тесты

```bash
uv run pytest -q
```
