FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    LEARNINGS_PATH=/data/learnings.zip

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /leaffliction

# CPU-only torch: the CUDA build would add several GB to the image
COPY requirements.txt .
RUN pip install --no-cache-dir torch \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY .flake8 Makefile Distribution.py Augmentation.py Transformation.py \
     train.py predict.py ./
COPY leaffliction ./leaffliction
COPY visualizer ./visualizer
COPY tests ./tests

EXPOSE 8000

# the model is not in the image: mount it at run time
#   docker run -p 8042:8000 -v "$PWD/learnings.zip":/data/learnings.zip:ro leaffliction
CMD ["python", "visualizer/server.py", "--host", "0.0.0.0", "--port", "8000"]
