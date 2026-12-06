# Leaffliction demo (Docker)

Веб-страница для защиты: объясняет пайплайн и прогоняет загруженный лист через аугментации / трансформации / predict.

**Не сдавать в git 42** — в репозитории только программы и `signature.txt`.

## Запуск

```bash
cd demo
docker compose up --build
```

Открой http://localhost:8080

## С моделью и датасетом

`docker-compose.yml` монтирует `../learnings.zip` и `../images` только для чтения: в образ они не входят, держи их в корне проекта.

## Без Docker

```bash
source ../.venv/bin/activate
pip install -r requirements.txt
cd ..
PYTHONPATH=. python demo/app.py
```
