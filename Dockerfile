# The base image is pinned by digest (python:3.11-slim, multi-arch index), so
# a rebuild cannot silently pick up a different base. To move to a newer one:
#   docker buildx imagetools inspect python:3.11-slim   # prints the digest
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

WORKDIR /app

# requirements.lock holds the exact version and file hashes of every
# dependency; --require-hashes refuses anything else. Build with
#   --build-arg REQUIREMENTS=requirements.txt
# only to resolve new versions when upgrading (see scripts/make_lock.py).
ARG REQUIREMENTS=requirements.lock
COPY requirements.txt requirements.lock ./
RUN if [ "$REQUIREMENTS" = "requirements.lock" ]; then \
      pip install --no-cache-dir --require-hashes -r requirements.lock; \
    else \
      pip install --no-cache-dir -r "$REQUIREMENTS"; \
    fi

COPY . .

# Paper trading state and models persist via mounted volumes
VOLUME ["/app/paper_trading", "/app/paper_trading_us", "/app/models", "/app/config"]

ENTRYPOINT ["python", "-m", "kabu_trader.cli"]
CMD ["monitor", "--paper"]
