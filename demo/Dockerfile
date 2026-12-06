FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
COPY demo/requirements.txt /app/demo/requirements.txt
# CPU-only torch: the CUDA build would add several GB to the image.
RUN pip install --no-cache-dir torch \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/requirements.txt -r /app/demo/requirements.txt

COPY leaffliction /app/leaffliction
COPY Distribution.py Augmentation.py Transformation.py predict.py train.py /app/
COPY demo /app/demo

ENV PORT=8080
ENV PYTHONUNBUFFERED=1
EXPOSE 8080

WORKDIR /app/demo
CMD ["gunicorn", "-b", "0.0.0.0:8080", "-w", "1", "--timeout", "120", "app:app"]
