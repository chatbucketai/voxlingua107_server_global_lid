# ---- Stage 1: Build ----
# Python deps into /opt/venv, then the model baked in as real files and loaded
# once exactly as at startup, so the container never downloads or writes
# anything.
FROM cgr.dev/chainguard/wolfi-base AS builder
RUN apk add --no-cache python-3.11 py3.11-pip libsndfile ffmpeg
RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY auth.py server.py ./
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('speechbrain/lang-id-voxlingua107-ecapa', local_dir='/app/model_cache')" \
 && python -c "import server; server.load_model()" \
 && rm -rf /app/model_cache/.cache /app/__pycache__ \
 && chmod -R a+rX /app/model_cache \
 && pip uninstall -y pip setuptools wheel

# ---- Stage 2: root filesystem with only Wolfi's Python 3.11 + audio libs ----
FROM cgr.dev/chainguard/wolfi-base AS rootfs
RUN apk add --no-cache --initdb --root /rootfs \
        --keys-dir /etc/apk/keys --repositories-file /etc/apk/repositories \
        python-3.11 libsndfile ffmpeg ca-certificates-bundle tzdata \
 && rm -rf /rootfs/var/cache/apk \
 && mkdir -p -m 1777 /rootfs/tmp

# ---- Stage 3: Runtime - no shell, no package manager, non-root ----
FROM scratch
COPY --from=rootfs /rootfs /
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --from=builder /app /app
ENV PATH=/opt/venv/bin:/usr/bin PYTHONUNBUFFERED=1 S2T_PORT=8000 HF_HUB_OFFLINE=1
USER 65532:65532
EXPOSE 8000
CMD ["python", "server.py"]
