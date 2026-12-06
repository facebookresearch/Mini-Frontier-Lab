FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir z3-solver==5.3.2.0
RUN pip install --no-cache-dir pycparser==3.12
