FROM node:24-bookworm-slim AS ui
WORKDIR /ui
COPY LICENSE NOTICE THIRD_PARTY_NOTICES.md /
COPY frontend/ ./
RUN npm install --global pnpm@11.25.0 && pnpm install --frozen-lockfile && pnpm run build

FROM python:3.12-slim AS runner
RUN apt-get update && apt-get install -y --no-install-recommends git && apt-get clean
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
WORKDIR /work

FROM runner AS controller
WORKDIR /app
COPY LICENSE NOTICE THIRD_PARTY_NOTICES.md ./
COPY backend backend
COPY worldmodel worldmodel
COPY prompts prompts
COPY configs configs
COPY examples examples
COPY --from=ui /ui/dist frontend/dist
RUN useradd -m operator && mkdir /data && chown operator /data
USER operator
ENV DATA_DIR=/data
CMD ["python","-m","uvicorn","backend.main:app","--host","0.0.0.0","--port","8765","--no-access-log"]
