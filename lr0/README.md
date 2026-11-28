# ЛР0. Воспроизводимый эксперимент: подбор гиперпараметров нейросети

Экспериментальный каркас (experiment harness): по одной команде обучает и
оценивает MLP на рукописных цифрах (scikit-learn `load_digits`, 8×8), сохраняет
всё для повторения в `runs/<run_id>/`, пишет журнал в MLflow (`mlflow.db`) и ищет
гиперпараметры в Optuna (`optuna.db`). Главный вопрос: дал ли подбор
гиперпараметров улучшение, большее случайного разброса по seed.

## Структура

```
configs/base.yaml        базовая конфигурация
configs/best.yaml        лучшая конфигурация (после поиска)
configs/search_space.yaml пространство поиска (читает search.py)
data/split.json          индексы train/val/test + (манифест data/manifest.json)
harness/                 пакет: config, data, model, run, trainer, repro, gitutil
train.py                 обучение и оценка одной конфигурации
search.py                поиск гиперпараметров Optuna
prepare_data.py          подготовка data/split.json и data/manifest.json
save_best.py             запись лучшего trial в configs/best.yaml
make_report.py           таблицы и графики отчёта из runs/ и optuna.db
tests/test_harness.py    проверки реализации (п. 3.4)
FORECAST.md              прогноз до запусков
REPORT.md                отчёт
```

## Установка

Требуется Python 3.10+. CPU достаточно.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Подготовка данных

```bash
python prepare_data.py
```

Создаёт `data/split.json` (1077 / 360 / 360) и `data/manifest.json` (источник,
версия scikit-learn, правило разбиения, SHA-256). Признаки делятся на 16.

## Запуск одной конфигурации

```bash
python train.py --config configs/base.yaml                 # обучение, оценка на val
python train.py --config configs/base.yaml --seed 3        # другой seed
python train.py --config configs/base.yaml --eval-test     # + оценка на test
python train.py --config configs/base.yaml --override train.lr=0.01
```

Итоговые запуски выполняются только из закоммиченного кода: каркас проверяет
`git status --porcelain` и отказывается начинать при незакоммиченных изменениях
(для отладочных запусков есть флаг `--allow-dirty`).

## Проверки реализации

```bash
python tests/test_harness.py
```

## Эксперименты

Прогноз зафиксирован в `FORECAST.md` и закоммичен до запусков.

### Эксперимент 1. Повторяемость и разброс

```bash
# два одинаковых запуска seed 0 (файлы должны совпасть)
python train.py --config configs/base.yaml --seed 0 --series rep
python train.py --config configs/base.yaml --seed 0 --series rep

# серия base_seeds: seed 1..5
for s in 1 2 3 4 5; do
  python train.py --config configs/base.yaml --seed $s --series base_seeds
done
```

### Эксперимент 2. Поиск гиперпараметров (40 trial, TPE + MedianPruner)

```bash
python search.py --n-trials 40
```

Поиск можно прервать (Ctrl+C) и продолжить: study хранится в `sqlite:///optuna.db`,
нумерация продолжится, а `MaxTrialsCallback(40, states=None)` доведёт число trial
до 40. После поиска:

```bash
python save_best.py            # -> configs/best.yaml
```

### Эксперимент 3. Честное сравнение

```bash
for s in 101 102 103 104 105; do
  python train.py --config configs/base.yaml --seed $s --series final_base --eval-test
  python train.py --config configs/best.yaml --seed $s --series final_best --eval-test
done
```

### Отчёт

```bash
python make_report.py          # -> report/tables.md, report/summary.json, report/figures/
```

## Воспроизводимость

Одинаковый `seed` при тех же коде, данных и окружении даёт те же результаты: seed
задаётся для `random`, NumPy и PyTorch, в `DataLoader` передаётся генератор с тем
же seed, `num_workers=0`, включён `torch.use_deterministic_algorithms(True)`,
число потоков фиксируется через `torch.set_num_threads` (`runtime.num_threads=1`).
