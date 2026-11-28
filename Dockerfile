# CPU-only image. Deliberately not a CUDA base: the heavy compute here is a
# one-off language-model scan whose results are cached to disk, so the image
# stays small and runs anywhere, and GPU is an optimisation rather than a
# requirement.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ABOPT_DEVICE=cpu \
    HF_HOME=/models

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential curl \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch

COPY . .
RUN pip install --no-cache-dir -e .

# Model weights are mounted, not baked: ESM-2 650M is 2.5 GB and belongs in a
# cached volume, not in every layer of every image.
VOLUME ["/models", "/app/runs"]

ENTRYPOINT ["abopt"]
CMD ["--help"]
