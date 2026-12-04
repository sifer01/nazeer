# syntax=docker/dockerfile:1
# Layers are ordered so that a source change rebuilds neither the dependencies nor the models.
FROM python:3.13-slim AS deps
COPY pyproject.toml /tmp/pyproject.toml
RUN python -m venv /opt/venv && python -c "import tomllib; p = tomllib.load(open('/tmp/pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + p['optional-dependencies']['telemetry']))" > /tmp/requirements.txt \
    && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt

# Bake the models in, so that a running container downloads nothing. models.py needs nothing else from the package.
FROM deps AS models
COPY src/nazeer/data/models.py /tmp/models/models.py
RUN cd /tmp/models && FASTEMBED_CACHE_PATH=/opt/models /opt/venv/bin/python -c \
    "from models import LocalEmbedder, LocalReranker; LocalEmbedder().embed_query('x'); LocalReranker().score('x', ['y'])"

FROM deps AS package
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN /opt/venv/bin/pip install --no-cache-dir --no-deps .

FROM python:3.13-slim
ENV PATH=/opt/venv/bin:$PATH FASTEMBED_CACHE_PATH=/opt/models HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
COPY --from=models --chmod=755 /opt/models /opt/models
COPY --from=package /opt/venv /opt/venv
WORKDIR /app
COPY corpus/cases.jsonl corpus/cases.jsonl
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin nazeer
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["uvicorn", "nazeer.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
