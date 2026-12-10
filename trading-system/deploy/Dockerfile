# syntax=docker/dockerfile:1
#
# tradesys - engine image.
#
#   docker build -f deploy/Dockerfile -t tradesys:local .        (from trading-system/)
#
# The image contains the package and its pinned dependencies, nothing else: the
# configuration is mounted at /etc/tradesys, secrets arrive as environment variables, and
# all state lives in the volume at /var/lib/tradesys (set system.data_dir to that path).
#
# Behind a TLS-inspecting proxy, hand its CA bundle to the build as a secret.  It is used
# for the package downloads only and is not stored in the image:
#
#   docker build --secret id=ca_bundle,src=/path/to/ca-bundle.crt -f deploy/Dockerfile ...

# The interpreter the test-suite ran on.
ARG PYTHON_VERSION=3.13

FROM python:${PYTHON_VERSION}-slim AS build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN --mount=type=secret,id=ca_bundle \
    if [ -s /run/secrets/ca_bundle ]; then export PIP_CERT=/run/secrets/ca_bundle; fi \
 && pip wheel --no-cache-dir --no-deps --wheel-dir /dist .

FROM python:${PYTHON_VERSION}-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN groupadd --gid 10001 tradesys \
 && useradd --uid 10001 --gid tradesys --home-dir /var/lib/tradesys --no-create-home \
            --shell /usr/sbin/nologin tradesys \
 && install -d -o tradesys -g tradesys -m 0700 /var/lib/tradesys \
 && install -d -m 0755 /etc/tradesys
# requirements.lock pins every dependency to the version the test-suite ran against.
RUN --mount=type=secret,id=ca_bundle \
    --mount=type=bind,from=build,source=/dist,target=/tmp/dist \
    --mount=type=bind,source=requirements.lock,target=/tmp/requirements.lock \
    if [ -s /run/secrets/ca_bundle ]; then export PIP_CERT=/run/secrets/ca_bundle; fi \
 && pip install --no-cache-dir --constraint /tmp/requirements.lock \
        "$(ls /tmp/dist/tradesys-*.whl)[postgres]"
USER tradesys
WORKDIR /var/lib/tradesys
VOLUME ["/var/lib/tradesys"]

# Healthy means: the engine's core loop wrote a heartbeat recently.  The start period
# covers state recovery, reconciliation and warm-up, before the first heartbeat exists.
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD ["tradesys", "health", "-c", "/etc/tradesys/system.yaml"]

# The watchdog is the process to run: it starts the engine, supervises it from outside,
# restarts it, and secures the venue itself if recovery keeps failing.
ENTRYPOINT ["tradesys"]
CMD ["watchdog", "-c", "/etc/tradesys/system.yaml"]
