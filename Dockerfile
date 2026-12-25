# ModelKnots with the driver for PostgreSQL. The README says how to use it.
#
#   docker build -t modelknots .
#
# No key and no password goes into the image. They come from the environment when it runs.

FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.18 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/modelknots
WORKDIR /src
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv sync --locked --no-dev --extra postgres --no-editable

FROM python:3.12-slim-bookworm
COPY --from=build /opt/modelknots /opt/modelknots
COPY docker/stand-by.py /opt/modelknots/stand-by.py
WORKDIR /var/lib/modelknots
COPY prompts prompts
# Any user may write here, so the container can run as whoever owns the folder that is mounted.
RUN mkdir config data && chmod 1777 . config data
ENV PATH=/opt/modelknots/bin:$PATH PYTHONUNBUFFERED=1 HOME=/tmp
USER 10001:10001
# As Ctrl+C, so that a run unloads everything when its container is stopped. It needs far more than
# the 10 seconds that Docker usually gives it.
STOPSIGNAL SIGINT
ENTRYPOINT ["modelknots"]
