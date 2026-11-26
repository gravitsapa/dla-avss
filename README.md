# AVSS

Модель HTDemucs с визуальным энкодером ViT разделения смеси двух голосов по аудио и видео движений губ.

Демо-ноутбук:
[demo.ipynb](demo.ipynb)

## Установка

Все команды выполняются из корня репозитория.

```bash
git clone --branch main https://github.com/gravitsapa/dla-avss.git
cd dla-avss
conda create -n AVSS -c conda-forge python=3.12
conda activate AVSS
python -m pip install -r requirements.txt
```

Можно использовать другой менеджер окружения.

## Использование

### Скачивание весов

```bash
python download_resources.py
```

Чекпоинт скачивается в `saved/model_best.pth`. Для другой ссылки и пути доступны аргументы `--checkpoint-url` и `--output`.

### Обучение

```bash
python train.py --config-name htdemucs_vit dataset_dir="data/dla_dataset"
```

Обучение использует Comet: предварительно настройте авторизацию, например переменную окружения `COMET_API_KEY`.

### Инференс на DLA Dataset

Ожидаются папки `audio/<split>/mix`, `audio/<split>/s1`, `audio/<split>/s2` и общая папка `mouths` в корне датасета. Для `test` эталоны необязательны.

```bash
python inference.py --config-name inference dataset_dir="data/dla_dataset" split=test ~writer
```

Для валидации замените `split=test` на `split=val`. Параметр `~writer` отключает Comet, для включения используйте `writer=cometml`.

Результаты:

```text
saved/inference/htdemucs-vit-inference/
  metrics.json
  predictions/inference/
    s1_predictions/<id1>_<id2>.wav
    s2_predictions/<id1>_<id2>.wav
```


### Инференс на кастомном датасете

```text
data/custom_dataset/
  audio/
    mix/<id1>_<id2>.wav
    s1/<id1>_<id2>.wav
    s2/<id1>_<id2>.wav
  mouths/
    <id1>.npz
    <id2>.npz
```

Папки `s1/s2` необязательны для инференса. Если присутствуют обе, рассчитываются метрики качества.

```bash
python inference.py --config-name inference_custom dataset_dir="data/custom_dataset" experiment_name=htdemucs-vit-inference-custom ~writer
```

Результаты появятся в `saved/inference/htdemucs-vit-inference-custom/predictions/inference/`.

### Расчёт метрик

Скрипт выводит средние SI-SNRi, SDRi, PESQ и STOI на стандартный вывод. Нужно указать корректные пути до смесей, предсказаний и эталонов.

```bash
python calculate_metrics.py --mix-dir "data/dla_dataset/audio/val/mix" --predictions-dir "saved/inference/htdemucs-vit-inference/predictions/inference" --s1-dir "data/dla_dataset/audio/val/s1" --s2-dir "data/dla_dataset/audio/val/s2"
```

Для кастомного датасета:

```bash
python calculate_metrics.py --mix-dir "data/custom_dataset/audio/mix" --predictions-dir "saved/inference/htdemucs-vit-inference-custom/predictions/inference" --s1-dir "data/custom_dataset/audio/s1" --s2-dir "data/custom_dataset/audio/s2"
```

### Бенчмарк

```bash
python benchmark.py --config-name benchmark dataset_dir="data/dla_dataset" split=test ~writer
```

Результат бенчмарка будет в `saved/inference/htdemucs-vit-benchmark/benchmark.json`.

## Шаблон

Репозиторий основан на [шаблоне проекта PyTorch](https://github.com/Blinorot/pytorch_project_template).

## Generative AI Disclosure

Генеративный ИИ не был использован.

## Лицензия

Проект распространяется по лицензии [MIT](LICENSE).

[![Лицензия MIT](https://img.shields.io/badge/Лицензия-MIT-blue.svg)](LICENSE)
