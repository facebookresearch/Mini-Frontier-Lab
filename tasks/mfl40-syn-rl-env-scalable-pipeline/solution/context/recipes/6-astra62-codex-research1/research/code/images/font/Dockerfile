FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libharfbuzz0b=6.0.0+dfsg-3 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir fonttools==4.68.0
