# Container-image Lambda for the live chat WebSocket handler and the AI
# review. One image; infra/infra/chat_stack.py picks the handler per
# function with a `cmd` override.
#
# The AWS Lambda base image as both build and runtime base, so anything
# compiled is built against the libc Lambda actually runs.
FROM public.ecr.aws/lambda/python:3.12

COPY --from=ghcr.io/astral-sh/uv:0.12.7 /uv /bin/uv

WORKDIR ${LAMBDA_TASK_ROOT}

COPY pyproject.toml uv.lock ./
COPY src ./src

# LAMBDA_TASK_ROOT is not a venv, so the lockfile is exported to a plain
# requirements file and installed into it. The package itself is copied in
# directly rather than installed (--no-emit-project).
RUN uv export --locked --no-dev --no-emit-project -o /tmp/requirements.txt \
    && uv pip install --target "${LAMBDA_TASK_ROOT}" -r /tmp/requirements.txt \
    && cp -r src/websocket_service "${LAMBDA_TASK_ROOT}/websocket_service" \
    && rm -rf pyproject.toml uv.lock src /tmp/requirements.txt

CMD ["websocket_service.live_handler.lambda_handler"]
