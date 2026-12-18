# FreeSurfer's own image (amd64 only). It sets FREESURFER_HOME and PATH itself; the
# license is not in it: the app gets it from Lok (the freesurfer_license setting).
FROM freesurfer/freesurfer:7.4.1

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN mkdir /app
WORKDIR /app

# A uv-managed Python, not FreeSurfer's fspython; outside /app, so copying the project
# below cannot replace it with a host .venv.
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_PREFERENCE=only-managed
# The dependencies alone first, so a change to the code does not install them again.
COPY pyproject.toml uv.lock .python-version /app/
RUN uv sync --frozen --no-dev --no-install-project

ENV PATH="/opt/venv/bin:$PATH"

# The whole project: the app target may be any module in it, not only app.py.
COPY . /app
RUN uv sync --frozen --no-dev

# The version of this build, when it is not the one the source declares: a build from
# a branch is passed it by `arkitekt plugin release`. Empty for a release proper.
ARG ARKITEKT_APP_VERSION=""
ENV ARKITEKT_APP_VERSION=$ARKITEKT_APP_VERSION
