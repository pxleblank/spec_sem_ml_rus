# STGBLAM: Оценка деградации батарей

- В чистом окружении Python 3.13 выполните `python -m pip install -r requirements.txt`, затем `python main.py --help`.
- Для воспроизведения исходного окружения Windows x64, CPython 3.13 и CUDA 12.8 используйте вместо общего списка `python -m pip install -r requirements.windows-cu128.txt`. Установка загрузит большие пакеты PyTorch.
- NASA использует файлы MAT и SciPy, CALCE — таблицы XLSX и openpyxl. Перед обучением проверьте наличие файлов. Загрузчик может перейти на синтетические данные, если не удалось получить реальные.
- Пути данных: ожидается структура `./data/nasa` и `./data/calce`

## Полный пайплайн
- Загрузка сырых циклов и извлечение health-индикаторов.
- Глобальное масштабирование признаков и целевой (`MinMaxScaler`).
- Глобальный отбор признаков по корреляции (топ `FEATURE_SIZE`).
- Формирование последовательностей длиной `SEQUENCE_LENGTH`.
- Построение `corr_features` для SpatialGCN из обучающего (или тестового при оценке) набора.
- Обучение `STGBLAM` с сохранением модели + скейлеров + индексов признаков.
- Оценка с денормализацией и метриками (`R2`, `MAE`, `RMSE`).

## Обучение
```
python main.py --dataset NASA --batteries B0005 B0006 --train
```
- Модель сохранится в `saved_models/stgblam_NASA_B0005_B0006.pth` вместе со скейлерами и глобальными индексами признаков.

## Оценка
```
python main.py --dataset NASA --batteries B0025 B0030 --evaluate --model_path saved_models/stgblam_NASA_B0005_B0006.pth
```
- В режиме оценки используется `eval-only`: данные НЕ делятся на train/test.
- Логи: `Данные для оценки подготовлены: <N> samples`.
- Признаки и скейлеры берутся из чекпоинта, чтобы избежать рассогласования с обучением.

## Почему раньше показывало «368 train, 92 test samples» при --evaluate?
- Ранее данные всегда делились в `prepare_data`, независимо от режима.
- Теперь при `--evaluate` мы передаём `eval_only=True` и используем сохранённые скейлеры и индексы признаков — разбиения нет.

## CALCE
```
python main.py --dataset CALCE --batteries CS2_35 CS2_36 --train
python main.py --dataset CALCE --batteries CS2_37 CS2_38 --evaluate --model_path saved_models/stgblam_CALCE_CS2_35_CS2_36.pth
```

## Конфиг (важное)
- `SEQUENCE_LENGTH`, `FEATURE_SIZE`, `BATCH_SIZE`, `EPOCHS`, `TRAIN_TEST_SPLIT` настраиваются в `config.py`.
- `FEATURE_SIZE` определяет число глобально выбранных признаков по корреляции.

## Примечания
- Если старый чекпоинт не содержит скейлеры/индексы, скрипт предупредит и пересчитает их — возможна деградация качества.
- Оценка строит `corr_features` из тестового набора, обучение — из train.
