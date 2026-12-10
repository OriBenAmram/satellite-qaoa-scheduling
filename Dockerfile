# Docker image for the satellite-scheduling QAOA project (roadmap item 3.2).
#
# An IMAGE is a frozen, portable copy of an environment: OS + Python + packages + our code.
# A CONTAINER is one running instance of that image.
# The same image runs on a laptop, in GitLab CI (3.3) and in Kubernetes (3.4),
# so all three use exactly the same environment.
#
# Build:  docker build -t satellite-qaoa:3.2 .
# Run:    docker run --rm satellite-qaoa:3.2          (runs the test suite)

# 1. Base image: a small Debian Linux with Python 3.12 (the same one GitLab CI uses).
FROM python:3.12-slim

# 2. Python settings for containers:
#    - don't write .pyc files (nothing to reuse in a throwaway container)
#    - print output immediately, so logs show up live in Docker / Kubernetes
#    - matplotlib needs a writable folder for its cache
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

# 3. All following commands run inside /app in the image.
WORKDIR /app

# 4. Install packages BEFORE copying our code.
#    Docker caches each step as a "layer". requirements.txt rarely changes, so this
#    slow step is reused on rebuilds; only the fast "copy code" layer is redone.
#    Versions are pinned in requirements.txt, which makes the build deterministic.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy our code (.dockerignore keeps secrets, .venv, .git and results out).
COPY conftest.py ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY run_*.py ./

# 6. Don't run as root: if something goes wrong inside, it has fewer permissions.
#    The runner scripts write to results/, so that folder belongs to this user.
RUN useradd --create-home qaoa \
    && mkdir -p /app/results \
    && chown qaoa:qaoa /app/results
USER qaoa

# 7. Default command: run the tests, as a self-check that the image works.
#    Kubernetes (3.4) will override this with the QAOA run script.
#    "-p no:cacheprovider" stops pytest writing a cache folder into /app.
CMD ["python", "-m", "pytest", "tests/", "-q", "-p", "no:cacheprovider"]
