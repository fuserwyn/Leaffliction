# Leaffliction

Распознавание болезней листьев яблони и винограда по фотографии: анализ
датасета, аугментация, трансформации изображения и свёрточная нейросеть
(PyTorch). Точность на validation — **99.93 %** (1443 / 1444).

## Структура

Программы сабжекта лежат в корне и только разбирают аргументы командной
строки. Вся логика — в пакете `leaffliction/`, разложенном по слоям: от
файлов на диске до предсказания.

```
Leaffliction/
├── Distribution.py        Part 1: диаграммы распределения классов
├── Augmentation.py        Part 2: 6 аугментаций / балансировка датасета
├── Transformation.py      Part 3: маска листа и признаки
├── train.py               Part 4: обучение -> learnings.zip + signature.txt
├── predict.py             Part 4: класс картинки / точность по папке
├── signature.txt          sha1 архива learnings.zip
├── leaffliction/
│   ├── config.py          IMG_SIZE = 128, расширения картинок
│   ├── cli.py             run(): ошибки без traceback
│   ├── data/              images.py (чтение), dataset.py (классы, split)
│   ├── augmentation/      transforms.py (Flip, Rotate, Skew, Shear, Crop,
│   │                      Distortion), balance.py (добивка классов)
│   ├── transformation/    mask.py (маска Оцу, болезнь), features.py (ROI,
│   │                      форма, ориентиры, blur), histogram.py
│   ├── model/             network.py (LeafNet), preprocessing.py,
│   │                      storage.py (save/load), device.py (MPS/CUDA/CPU)
│   ├── training/          trainer.py (AdamW + OneCycle), evaluation.py,
│   │                      learnings.py (zip, sha1)
│   ├── prediction/        predictor.py (predict, точность по папке)
│   └── plots/             окна matplotlib каждой программы
├── visualizer/            3D-тур по пайплайну с формулами и кодом
├── tests/test_layers.py   тесты каждого слоя на синтетических картинках
├── demo/                  веб-страница: загрузить лист и получить диагноз
├── scripts/school_setup.sh  установка на компьютере 42 (make school)
├── Makefile, Dockerfile
└── requirements.txt
```

## Запуск

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

./Distribution.py images
./Augmentation.py "images/Apple_rust/image (1).JPG"
./Augmentation.py images                  # -> augmented_directory/
./Transformation.py "images/Grape_Esca/image (1).JPG"
./Transformation.py -src images/Grape_Esca -dst out -mask -roi
./train.py images --sign                  # -> learnings.zip + signature.txt
./predict.py learnings/validation         # точность
./predict.py "images/Apple_rust/image (1).JPG"
```

`make help` перечисляет те же команды. `make lint` — flake8 на весь проект,
`make test` — тесты слоёв, `make check-signature` — сверка подписи.

Датасет (`images/`) и `learnings.zip` в репозиторий не входят: они
слишком большие. Подпись `signature.txt` проверяется так:

```bash
shasum learnings.zip | diff - signature.txt   # пустой вывод = совпало
```

## Запуск в школе 42

Пошагово (обучение, vogsphere, защита на компе проверяющего): [SCHOOL.md](SCHOOL.md).

На компьютерах 42 маленькая квота в home, поэтому всё тяжёлое
(virtualenv с torch на ~1 ГБ, `learnings.zip`, распакованные `learnings/` и `images/`)
кладётся в `/sgoinfre/goinfre/Perso/$USER/leaffliction`. В проекте остаются
только ссылки, и команды из чек-листа работают без изменений.

```bash
git clone https://github.com/fuserwyn/Leaffliction.git leaffliction && cd leaffliction
make school L=~/Downloads/learnings.zip D=~/Downloads/leaves.zip
source .venv/bin/activate
make check                 # подпись + flake8 + тесты
./Distribution.py images   # дальше по чек-листу
make visual                # 3D-тур на http://127.0.0.1:8042

make purge                 # после защиты: удалить всё, что создал make school
```

- `L=` — подписанный `learnings.zip`. Скрипт его **копирует** (оригинал не трогается)
  и сразу сверяет sha1 с `signature.txt`. Без `L=` он ищет файл в проекте,
  `~/Downloads`, `~/goinfre` и в sgoinfre.
- `D=` — `leaves.zip` с датасетом (нужен для частей 1–3 на `images/`).
- torch ставится в CPU-сборке: CUDA-версия весит несколько ГБ.
- `make school-docker L=...` — то же плюс Docker-образ визуализатора
  (хранилище образов переносится из home в sgoinfre, Podman тоже поддерживается).
- Не запускайте в школе `make install` или `pip install -r requirements.txt` без venv:
  pip поставит CUDA-сборку torch (~3 ГБ) в home и забьёт квоту. Если это уже случилось,
  `make free-home` покажет, что занято, и после подтверждения очистит кеш pip и удалит torch/nvidia из `~/.local`.
- Повторный запуск безопасен: готовые шаги пропускаются.

### Обучение в школе и защита на компе проверяющего

```bash
# до защиты, в своей сессии (после make school D=.../leaves.zip)
make train-school      # обучение на CPU в фоне, zip в sgoinfre, подпись, спросит про git push
make train-log         # снова следить за обучением (и завершить, если терминал закрывали)
make share             # положить подписанный zip в /sgoinfre/goinfre/Perso/$USER/leaffliction-share

# на компе проверяющего
git clone https://github.com/fuserwyn/Leaffliction.git leaffliction && cd leaffliction
make school            # найдёт zip на sgoinfre по sha1 из signature.txt
make check-signature   # signature OK
```

Обучать во время защиты нельзя: каждое обучение даёт новый zip с другим sha1,
и он не совпадёт с `signature.txt` в git. Повторное обучение без `FORCE=1` скрипт не запустит.
sgoinfre, а не goinfre: goinfre есть только на одном компе, sgoinfre видят все компы школы.
  Все опции: `./scripts/school_setup.sh --help`.

## Модель

Вход 3×128×128, четыре блока `(Conv 3×3 → BatchNorm → ReLU) × 2 → MaxPool`
(32 → 64 → 128 → 256 каналов), global average pooling, Dropout 0.3,
Linear на 8 классов — 1 175 272 параметра. Обучение: 15 эпох, батч 64,
AdamW (weight decay 1e-4), OneCycleLR до 2e-3, cross-entropy с label
smoothing 0.05. Validation (20 % каждого класса) отделяется **до**
аугментации, поэтому копии одной картинки не попадают в обе части.

## 3D-визуализатор

Пошаговый тур, как в проекте multilayer-perceptron: одна картинка из
validation проходит весь пайплайн, на каждом шаге — формула с настоящими
числами этой картинки, код, который её считает (с подсветкой строк), и
3D-сцена (карты признаков — реальные активации сети).

```bash
make visual                 # http://127.0.0.1:8042/tour3d.html
make docker-visual          # то же в Docker, learnings.zip монтируется
```

Модель и картинки берутся из `learnings.zip` (или `LEARNINGS_PATH`).
