# linux/amd64. Digest verified against the Docker Official Images registry.
FROM python:3.10-slim-bookworm@sha256:db6ee5170ebce0f4d165af242e8e77addc08bd9ffc37e8b1815752cf027aa4f8

ENV PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
    ESR_ENABLE_LARGE=0 TMPDIR=/tmp XDG_CACHE_HOME=/tmp/.cache

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 esr \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin esr

COPY requirements-local-py310.txt pyproject.toml LICENSE THIRD_PARTY_NOTICES.md ./
RUN python -m pip install --only-binary=:all: --require-hashes -r requirements-local-py310.txt
COPY src/ src/
RUN python -m pip install --no-deps --no-build-isolation . \
    && python -m pip check
COPY app.py ui.css ./
COPY .streamlit/config.toml .streamlit/config.toml
COPY ui/ ui/
COPY samples/ samples/

USER 10001:10001
EXPOSE 8501
ENTRYPOINT ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false", "--server.maxUploadSize=20", "--", "--local"]
