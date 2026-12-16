# ДЗ 4 и ДЗ 5. Прогноз спроса по Online Retail

Один проект на двух домашних заданиях: данные, очистка, панель рядов, разбиение и метрики общие.

- ДЗ 4 (`analysis.ipynb`): вероятностный прогноз P10/P50/P90 на 14 дней, DeepAR (GluonTS) против seasonal-naive.
- ДЗ 5 (`analysis_hw5.ipynb`): интерпретируемый N-BEATS (NeuralForecast), вклады компонент level / trend / seasonality, сравнение с P50 baseline из ДЗ 4.

## Запуск

```bash
pip install -r requirements.txt
jupyter notebook          # открыть analysis.ipynb или analysis_hw5.ipynb и выполнить сверху вниз
```

Ноутбуки запускать из корня репозитория. Файл `data/Online Retail.xlsx` скачивается с
[UCI](https://archive.ics.uci.edu/dataset/352/online+retail), если его нет в `data/` (можно положить вручную, в git он не хранится).

Обученные модели (`artifacts/`) и прогнозы (`results/`) лежат в репозитории, поэтому ноутбуки проходят примерно за минуту.
Полный пересчёт: поставить `tuning.use_cache: false` в `config.yaml` и удалить `results/forecasts_test.csv.gz`
и `results/hw5_nbeats_test.csv.gz`. ДЗ 4 пересчитывается около 20 минут, ДЗ 5 около 10 минут на CPU.
Из-за случайности обучения и сэмплирования числа могут немного отличаться. ДЗ 5 читает прогнозы baseline из
`results/forecasts_test.csv.gz`, поэтому этот файл должен лежать в репозитории.

## Структура

- `analysis.ipynb`, `analysis_hw5.ipynb` - ноутбуки с таблицами, графиками и выводами
- `config.yaml` - все гиперпараметры (общие, секция `model` и `tuning` для ДЗ 4, секция `hw5` для ДЗ 5)
- `src/data.py` - загрузка, очистка, панель, разбиение, группы (общий)
- `src/baseline.py`, `src/evaluation.py`, `src/utils.py` - baseline, метрики, графики (общие)
- `src/model.py`, `src/tuning.py` - DeepAR (ДЗ 4)
- `src/nbeats.py` - N-BEATS: данные, обучение, прогноз, вклады компонент (ДЗ 5)
- `results/` - прогнозы, таблицы метрик, графики
- `artifacts/` - обученные кандидаты (`tuning/` для ДЗ 4, `nbeats/` для ДЗ 5)

## Протокол (общий)

- Ряд - `StockCode`, шаг - день, таргет - сумма `Quantity`.
- train до 2011-09-15, validation 2011-09-16 - 2011-10-13 (2 окна), test 2011-10-14 - 2011-12-08 (4 окна по 14 дней).
- В оценке 2762 товара с продажами в train и не менее чем 10 днями продаж, одинаково для всех моделей.
- Группы по доле дней с продажами в train: regular (от 0.40), intermittent (0.15-0.40), sparse (меньше 0.15).
- Гиперпараметры выбираются по validation, модели не переобучаются на test; в каждой точке история заканчивается за день до origin.

## Результаты на test

ДЗ 4, вероятностный прогноз:

| Модель | MAE P50 | pinball P10 | pinball P50 | pinball P90 | покрытие P10-P90 | ширина |
|---|---|---|---|---|---|---|
| DeepAR | 6.753 | 0.757 | 3.377 | 3.305 | 0.903 | 18.7 |
| seasonal-naive (12 нед.) | 6.579 | 0.763 | 3.290 | 3.520 | 0.851 | 12.8 |

ДЗ 5, точечный прогноз N-BEATS против P50 baseline:

| Модель | MAE | MASE (среднее) | MASE (медиана) |
|---|---|---|---|
| N-BEATS | 6.828 | 1.534 | 0.660 |
| seasonal-naive P50 | 6.579 | 1.506 | 0.652 |

Метрики по группам и выводы - в ноутбуках, таблицы в `results/metrics_test.csv` и `results/hw5_metrics.csv`.

Запускалось на Python 3.12 и 3.13 (gluonts 0.17.0, neuralforecast 3.4.0, torch 2.15.0, lightning 2.6.6).
