FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.7 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

# awscrt (pulled in by smithy-http[awscrt], which the Nova Sonic
# bidirectional stream requires - see pipeline/speech_to_speech.py) is a
# compiled C extension. It publishes manylinux wheels for this platform,
# so this is insurance for a wheel-less fallback rather than a build that
# is known to be needed - it previously served webrtcvad, which had no
# prebuilt wheel and is now gone.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first, without the project itself, so this layer
# stays cached as long as the lockfile doesn't change - editing source
# below doesn't trigger a full dependency reinstall.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-dev

COPY pyproject.toml uv.lock ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

FROM python:3.12-slim AS final

RUN useradd --create-home --uid 10001 appuser
COPY --from=builder --chown=appuser:appuser /app /app
ENV PATH="/app/.venv/bin:$PATH"

WORKDIR /app
USER appuser

EXPOSE 8080
ENV HEALTH_PORT=8080
CMD ["sh", "-c", "uvicorn voice_ai.main:app --host 0.0.0.0 --port ${HEALTH_PORT}"]
