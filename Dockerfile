FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY docker/entrypoint.sh /usr/local/bin/gsb-entrypoint.sh
RUN chmod +x /usr/local/bin/gsb-entrypoint.sh

EXPOSE 8000

# The default command is a supervisor loop that restarts uvicorn in place so a
# process restart keeps the container's IPC namespace (and /dev/shm slots).
# The reviewer service overrides this with `python -m app.reviewer ...`.
CMD ["/usr/local/bin/gsb-entrypoint.sh"]
