# Как воспроизвести решение

[К решению](../README.md) · [Данные](data.md) · [Результаты](experiments.md)

Все команды выполняются из корня репозитория. Проверенное окружение — Python 3.13, macOS на Apple M4 с 16 ГБ общей памяти. Для запуска через `make` нужен GNU Make. Демонстрация и оценка CSV работают на стандартной библиотеке Python.

```bash
git clone https://github.com/areluvvvv/avito-price-extraction.git
cd avito-price-extraction
python3 src/demo.py
```

В демонстрации начальный ответ задан как `NONE`. Она показывает кандидатов и работу правил на искусственных репликах. Оценки качества ниже относятся к прогонам на данных задания.

## 1. Входные файлы

Положите исходные CSV в корень проекта. Файлы читаются как UTF-8 с разделителем-запятой.

| Файл | Строк | Поля |
|---|---:|---|
| `train.csv` | 19 876 | `chat_id,vertical,payload,target` |
| `val.csv` | 3 621 | `chat_id,vertical,payload,target` |
| `test.csv` | 3 349 | `chat_id,vertical,payload` |

В `payload` находится массив JSON в порядке отправки. У каждого сообщения есть строка `text` и логическое поле `side`. Значение `false` соответствует покупателю, `true` — продавцу. Значения `chat_id` читаются как строки. Для обучения нужны все три файла, поскольку скрипты сохраняют оценки на едином индексе кандидатов.

## 2. Проверка без ускорителя

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
make test
make smoke
```

`make test` проверяет в том числе разбиение, изоляцию меток при калибровке, порядок вариантов Qwen, границы сумм и подсчёт Macro-F1. `make smoke` обучает CatBoost на небольшом искусственном наборе во временной папке, удаляет оттуда размеченные файлы и сверяет повторный прогноз с исходным. Обе команды обходятся без данных задания.

Для работы на исходных данных выполните следующие команды.

```bash
make audit
make cpu
make predict-cpu
cmp outputs/cpu/answer.csv outputs/cpu/predictions.csv
```

`make cpu` обучает классификатор и ранжировщик на пяти фолдах. В `outputs/cpu/` сохраняются деревья, пороги в `metrics.json`, `validation.csv` и `answer.csv`. После обучения `make predict-cpu` использует только сохранённые модели, пороги и `test.csv`. Команда записывает отдельный `predictions.csv`. Сравнение через `cmp` имеет смысл при неизменном тестовом файле.

## 3. Базовый ансамбль с RuBERT-tiny2

В активном основном окружении установите оставшиеся зависимости.

```bash
python -m pip install -r requirements.txt
make baseline
```

При первом запуске нужен доступ к Hugging Face. Скрипт выбирает CUDA, MPS или CPU в этом порядке. В каталоге `runs/` сохраняются деревья, обучаемые параметры энкодера, оценки по фолдам и `metrics.json`. В корне появляется `answer.csv` базовой модели.

- `python src/run.py evaluate` пересчитывает калибровку и прогноз из сохранённых оценок.
- `python src/predict.py --output predicted_base.csv` загружает модели и повторяет базовый прогноз для `test.csv` без чтения размеченных данных.

## 4. Полная версия на Apple Silicon

Для RuBERT-base используется PyTorch MPS. Для Qwen требуется MLX в отдельном окружении. Основное окружение оставьте активным. Если этап 3 пропущен, сначала установите `requirements.txt` в основное окружение.

```bash
python3.13 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -r requirements-mlx.txt
make preflight
```

Для полного обучения с нуля выполните `make train`, затем `make refine`. Если базовые модели уже обучены, продолжите с нужного этапа в таком порядке.

```bash
make encoder
make cascade
make qwen
make ensemble
make refine
```

| Этап | Результат |
|---|---|
| `encoder` | Окна RuBERT-base до 512 токенов, чекпойнты и прогнозы пяти фолдов в `context12/` |
| `cascade` | Детектор предложения, выбор суммы и уточнение границ в `outputs/cascade/` |
| `qwen` | Подготовка запросов, обучение LoRA, `qadapter.safetensors` и `outputs/qscore.json` |
| `ensemble` | Выбор моделей, проверка правил, прогнозы для val и test, `outputs/training_metrics.json` |
| `refine` | Уточнение цен и проверка итоговых CSV в `outputs/refined/` |

При повторной сборке `make ensemble` считывает исходные CSV, `runs/metrics.json` и файлы оценок `runs/*.npz`, `context12/fold*.npz`, `outputs/cascade/{scores.npz,metrics.json}`, `results/docs.json` и `outputs/qscore.json`. Повторно загружать веса не требуется. После смены входных файлов нужно заново получить оценки для нового набора диалогов.

**Лучший проверенный на Stepik файл — `outputs/refined/answer.csv`.**

| Файл | Macro-F1 на Stepik |
|---|---:|
| `answer.csv` в корне после `make baseline` | 0.85349 |
| `answer_budget.csv` после подготовки очереди Qwen | 0.85506 |
| `outputs/joint/answer.csv` | 0.85905 |
| `outputs/services/answer.csv` | 0.88459 |
| `outputs/context/answer.csv` | 0.89636 |
| `outputs/offers/answer.csv` | 0.91199 |
| `outputs/refined/answer.csv` | **0.91822** |

### Повторная проверка цен

После `make ensemble` выполните `make refine`. Для этого этапа достаточно Python без дополнительных библиотек, исходных `val.csv` и `test.csv`, а также двух файлов `outputs/offers/{validation,answer}.csv`. Скрипт сопоставляет строки по `chat_id`, проверяет цены в исходных репликах и записывает новые файлы в `outputs/refined/`. Исходные прогнозы остаются в `outputs/offers/`.

```bash
make refine
python3 src/validate.py outputs/refined/answer.csv
```

## 5. Проверка результатов

Для проверки итоговых файлов достаточно стандартной библиотеки Python.

```bash
python3 src/validate.py outputs/refined/answer.csv --test test.csv
python3 src/score.py val.csv outputs/refined/validation.csv --json
```

Первая команда проверяет заголовок CSV, множество идентификаторов и дословное вхождение каждой цены в сообщение покупателя. Вторая рассчитывает F1 по категориям и Macro-F1 на val.

Для разбора ошибок и проверки устойчивости выполните команды из основного окружения.

```bash
python src/errors.py --predictions outputs/refined/validation.csv --baseline outputs/offers/validation.csv
python src/errors.py --predictions outputs/refined/validation.csv --baseline outputs/cpu/validation.csv
python src/audit.py --tokens --predictions outputs/refined/validation.csv
```

Первое сравнение показывает эффект `make refine`. Второе требует отдельно обученного варианта `make cpu`. Третья команда пересчитывает метрику без близких совпадений с train.

Для анализа промежуточных этапов есть отдельные команды. `make check` проверяет CSV от `joint` до `offers`, `make score` оценивает `offers`, а `make errors` сравнивает `offers` с `joint`. Команда `make experiments` сверяет прогнозы с отчётами обучения и выводит таблицы в Markdown.

## 6. Условия эксперимента

| Модель | Ревизия весов | Параметры |
|---|---|---|
| [RuBERT-tiny2](https://huggingface.co/cointegrated/rubert-tiny2/tree/e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae) | `e8ed3b0` | 4 эпохи, окно до 192 токенов |
| [RuBERT-base](https://huggingface.co/DeepPavlov/rubert-base-cased/tree/4036cab694767a299f2b9e6492909664d9414229) | `4036cab` | 3 эпохи, окно до 512 токенов |
| [Qwen2.5-7B-Instruct](https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit/tree/c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed) | `c26a38f` | 4 бита, LoRA на четырёх последних слоях, до 1 536 токенов |

Разбиение, перестановка вариантов Qwen и бутстреп используют начальное значение 42. Для фолда `k` у CatBoost и RuBERT-base задано `42 + k`, у RuBERT-tiny2 — `127 + k`, у каскада — `902 + k`. Для фолдов 0 и 1 у RuBERT-base бюджет пакета составлял 2 048 токенов, для остальных — 1 024. В исходном запуске обучение Qwen продолжилось с весов после 640 примеров с новым оптимизатором. [Код](../src/qfit.py) повторяет сброс состояния оптимизатора.

Время можно измерить командами `make benchmark-cpu`, `time python src/predict.py --device mps --output predicted_base.csv` и `make benchmark-qwen` после обучения соответствующей модели. Для Qwen используется та же выборка из 40 чатов при неизменных файлах. [Условия замеров](experiments.md) приведены рядом с результатами.

Сборка из сохранённых оценок воспроизвела файл отправки побайтно. При новом обучении результат может отличаться из-за численных различий на ускорителе. Исходные данные, кеши, веса, журналы и файлы ответов остаются локально.
