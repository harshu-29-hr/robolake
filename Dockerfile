# robolake web app as a container, for Google Cloud Run (or any host that runs containers).
#   docker build -t robolake .
#   docker run --rm -p 8080:8080 robolake        ->  http://127.0.0.1:8080

# --- build: install robolake and its web extra into /app/.venv with uv, exactly as uv.lock pins them ---
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --extra web --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --extra web --no-editable

# --- run: a small image with only Python and the installed packages, as a non-root user ---
FROM python:3.12-slim
RUN useradd --create-home --uid 10001 robolake
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/huggingface \
    PORT=8080
USER robolake
EXPOSE 8080
CMD ["robolake", "serve", "--host", "0.0.0.0"]
