# Image du pipeline vision (CPU). Les vidéos et les poids des modèles ne sont PAS dans l'image :
# ils sont montés au lancement dans /app/donnees (voir kinetix-infra/instances/vision).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics

# Bibliothèques système dont OpenCV a besoin
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch en version CPU d'abord (sinon pip télécharge CUDA, plus de 2 Go inutiles)
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2 \
    && pip install -r requirements.txt

COPY run.py analyser.py pyproject.toml ./
COPY vision ./vision
COPY configs ./configs
COPY eval ./eval

ARG VERSION=dev
ENV APP_VERSION=$VERSION

# Utilisateur non-root (uid 1000 : les dossiers montés sur la VM doivent lui appartenir)
RUN useradd --create-home --uid 1000 kinetix \
    && mkdir -p donnees eval/resultats eval/captures \
    && chown -R kinetix:kinetix donnees eval
USER kinetix

ENTRYPOINT ["python", "run.py"]
